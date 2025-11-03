import json
import os
os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')  # prefer tf.keras legacy loader
from typing import List, Tuple
from django.http import JsonResponse, HttpRequest, HttpResponse
from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.conf import settings
from django.core.exceptions import ValidationError
from django.contrib.auth.password_validation import validate_password
from PIL import Image, ImageStat
from io import BytesIO
import numpy as np
import logging
import h5py
import sys
import uuid
import imghdr
from .models import Analysis

# Add the project root to Python path to import our prediction service
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)
from disease_prediction_service import DiseasePredictionService

# Initialize logger first
logger = logging.getLogger(__name__)

# TensorFlow import with detailed error handling
try:
    import tensorflow as tf
    from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
    logger.info(f"TensorFlow {tf.__version__} imported successfully")
except ImportError as e:
    logger.error(f"TensorFlow import failed: {e}")
    tf = None
    densenet_preprocess = None
except Exception as e:
    logger.error(f"Unexpected error importing TensorFlow: {e}")
    tf = None
    densenet_preprocess = None

# Lazy-loaded global prediction service to avoid reloading per request
_PREDICTION_SERVICE = None

def _get_prediction_service():
    """Get or create the prediction service instance"""
    global _PREDICTION_SERVICE
    if _PREDICTION_SERVICE is None:
        try:
            # Try to load existing models first (prioritize the newly trained model)
            model_paths = [
                os.path.join(str(settings.BASE_DIR), 'my_model.h5'),  # Newly trained model
            ]
            
            model_loaded = False
            for model_path in model_paths:
                if os.path.exists(model_path):
                    logger.info(f"Attempting to load model: {model_path}")
                    _PREDICTION_SERVICE = DiseasePredictionService(
                        dataset_path=os.path.join(str(settings.BASE_DIR), 'Dataset'),
                        model_path=model_path
                    )
                    if _PREDICTION_SERVICE.model is not None:
                        model_loaded = True
                        logger.info(f"Successfully loaded model from {model_path}")
                        break
            
            if not model_loaded:
                # Create service without model - will use fallback
                _PREDICTION_SERVICE = DiseasePredictionService(
                    dataset_path=os.path.join(str(settings.BASE_DIR), 'Dataset')
                )
                logger.warning("No compatible model found, using fallback service")
                
        except Exception as e:
            logger.error(f"Error initializing prediction service: {e}")
            _PREDICTION_SERVICE = DiseasePredictionService(
                dataset_path=os.path.join(str(settings.BASE_DIR), 'Dataset')
            )
    
    return _PREDICTION_SERVICE

def _clear_model_cache():
    """Clear the cached prediction service to force reload"""
    global _PREDICTION_SERVICE
    _PREDICTION_SERVICE = None
    logger.info("Prediction service cache cleared - will reload on next request")

def clear_model_cache(request):
    """Debug endpoint to clear model cache"""
    _clear_model_cache()
    return JsonResponse({'status': 'success', 'message': 'Prediction service cache cleared'})

# Legacy function for backward compatibility - now uses prediction service
def _get_model():
    """Legacy function - now returns the model from prediction service"""
    service = _get_prediction_service()
    return service.model if service else None

# Legacy functions for backward compatibility - now use prediction service
def _get_class_names(num_classes: int) -> List[str]:
    """Legacy function - now gets class names from prediction service"""
    service = _get_prediction_service()
    return service.class_names if service else [f'Class {i}' for i in range(num_classes)]

def _prepare_image_for_densenet(img: Image.Image) -> np.ndarray:
    """Legacy function - now uses prediction service preprocessing"""
    service = _get_prediction_service()
    if service:
        return service.preprocess_image(img)
    else:
        # Fallback preprocessing
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img = img.resize((224, 224))
        arr = np.array(img, dtype=np.float32)
        arr = np.expand_dims(arr, axis=0)
        if densenet_preprocess is not None:
            arr = densenet_preprocess(arr)
        return arr

def _topk_from_logits(logits: np.ndarray, k: int = 3) -> Tuple[List[int], List[float]]:
    """Legacy function - converts logits to top-k predictions"""
    probs = tf.nn.softmax(logits, axis=-1).numpy().reshape(-1)
    indices = probs.argsort()[::-1][:k]
    confidences = probs[indices].tolist()
    return indices.tolist(), confidences


def index(request: HttpRequest) -> HttpResponse:
    return render(request, 'index.html')


def about(request: HttpRequest) -> HttpResponse:
    return render(request, 'About Us.html')


def login_page(request: HttpRequest) -> HttpResponse:
    if request.method == 'POST':
        username_or_email = request.POST.get('username')
        password = request.POST.get('password')
        # Simple lockout after multiple failed attempts (per session)
        fail_key = 'login_fail_count'
        lock_key = 'login_locked_until'
        from datetime import datetime, timedelta
        now_ts = datetime.utcnow().timestamp()
        locked_until = request.session.get(lock_key, 0)
        if now_ts < locked_until:
            return render(request, 'Login.html', { 'error': 'Too many failed attempts. Please try again later or reset your password.' })

        # Determine if input is email or username, but never reveal which is wrong
        username = username_or_email
        if '@' in (username_or_email or ''):
            try:
                user_obj = User.objects.get(email=username_or_email)
                username = user_obj.username
            except User.DoesNotExist:
                username = username_or_email  # continue with authenticate for generic error
        user = authenticate(request, username=username, password=password)
        if user:
            login(request, user)
            request.session[fail_key] = 0
            return redirect('image_upload')
        # Increment failure counter
        fails = int(request.session.get(fail_key, 0)) + 1
        request.session[fail_key] = fails
        if fails >= 5:
            request.session[lock_key] = now_ts + 15 * 60  # 15 minutes lockout
        return render(request, 'Login.html', { 'error': 'Login failed. Please check your credentials and try again.' })
    return render(request, 'Login.html')


def register_page(request: HttpRequest) -> HttpResponse:
    if request.method == 'POST':
        username = request.POST.get('username')
        email = request.POST.get('email')
        password = request.POST.get('password')
        confirm = request.POST.get('confirmpassword')
        # Username: 3-20 alphanumeric
        import re
        if not username or not re.fullmatch(r'[A-Za-z0-9]{3,20}', username or ''):
            return render(request, 'Register.html', { 'error': 'Username must be 3-20 characters, letters and digits only.' })
        # Email format
        from django.core.validators import validate_email
        try:
            validate_email(email)
        except ValidationError:
            return render(request, 'Register.html', { 'error': 'Please enter a valid email address.' })
        # Unique username/email
        if User.objects.filter(username=username).exists():
            return render(request, 'Register.html', { 'error': 'Username already exists' })
        if User.objects.filter(email=email).exists():
            return render(request, 'Register.html', { 'error': 'Email already registered' })
        # Password confirm and strength
        if not password or password != confirm:
            return render(request, 'Register.html', { 'error': 'Passwords do not match.' })
        try:
            validate_password(password)
        except ValidationError as ve:
            return render(request, 'Register.html', { 'error': ' '.join([str(m) for m in ve.messages]) })

        user = User.objects.create_user(username=username, email=email, password=password)
        login(request, user)
        return redirect('image_upload')
    return render(request, 'Register.html')


def doctors(request: HttpRequest) -> HttpResponse:
    return render(request, 'Doc.html')


def treatment(request: HttpRequest) -> HttpResponse:
    return render(request, 'Treatment.html')


@login_required
def image_upload(request: HttpRequest) -> HttpResponse:
    return render(request, 'image upload.html')


def logout_view(request: HttpRequest) -> HttpResponse:
    logout(request)
    return redirect('index')


def gallery(request: HttpRequest) -> HttpResponse:
    return render(request, 'gallery.html')


def contact(request: HttpRequest) -> HttpResponse:
    return render(request, 'contact.html')


def download_page(request: HttpRequest) -> HttpResponse:
    analysis_id = request.GET.get('id')
    analysis = None
    if analysis_id and str(analysis_id).isdigit():
        try:
            analysis = Analysis.objects.get(id=int(analysis_id))
        except Analysis.DoesNotExist:
            analysis = None
    context = {}
    if analysis:
        preds = analysis.results.get('predictions', []) if isinstance(analysis.results, dict) else []
        primary = preds[0] if preds else None
        context = {
            'analysis': analysis,
            'primary_disease': (primary or {}).get('disease', 'Unknown'),
            'primary_confidence': (primary or {}).get('confidence', ''),
            'symptoms_str': ', '.join(analysis.symptoms or []),
            'predictions': preds,
        }
    return render(request, 'download.html', context)


def predict(request: HttpRequest) -> JsonResponse:
    if request.method != 'POST':
        return JsonResponse({'error': 'Only POST allowed'}, status=405)

    image_file = request.FILES.get('image')
    symptoms_json = request.POST.get('symptoms')

    if not image_file:
        return JsonResponse({'error': 'No image provided'}, status=400)

    try:
        symptoms = json.loads(symptoms_json) if symptoms_json else []
    except json.JSONDecodeError:
        symptoms = []

    # Get prediction service
    try:
        service = _get_prediction_service()
        if not service:
            raise RuntimeError("Prediction service not available")
    except Exception as e:
        logger.error(f"Failed to get prediction service: {e}")
        return JsonResponse({
            'ok': False,
            'error': f'Prediction service unavailable: {str(e)}',
            'quality_ok': False,
            'predictions': [],
            'symptoms': symptoms,
            'filename': getattr(image_file, 'name', None),
        }, status=500)

    # Validate image quality and make prediction
    try:
        # Server-side validation
        MAX_SIZE = 10 * 1024 * 1024
        if getattr(image_file, 'size', 0) > MAX_SIZE:
            return JsonResponse({'ok': False, 'error': 'File too large. Maximum allowed size is 10 MB.'}, status=400)
        if not str(getattr(image_file, 'content_type', '')).startswith('image/'):
            return JsonResponse({'ok': False, 'error': 'Unsupported file type. Please upload an image file.'}, status=400)
        raw = image_file.read()
        buf = BytesIO(raw)
        try:
            img = Image.open(buf)
            img.verify()
        except Exception:
            return JsonResponse({'ok': False, 'error': 'Invalid image content.'}, status=400)
        buf.seek(0)
        img = Image.open(buf)
        
        # Validate image quality using the service
        quality_info = service.validate_image_quality(img)
        quality_ok = quality_info.get('quality_ok', False)
        
        # Make prediction using the service
        predictions_data = service.predict(img, top_k=3)

        # Format predictions for the frontend
        predictions = []
        for pred in predictions_data:
            predictions.append({
                'disease': pred['disease'],
                'confidence': pred['confidence'],
                'description': pred['description'],
                'symptoms': pred['symptoms'],
                'treatment': pred['treatment'],
                'urgency': pred['urgency'],
                'prevention': pred['prevention']
            })
        
        # Determine user-facing messaging for special cases
        user_message = None
        user_advice = None
        category = None

        # Case 1: Not a skin image or poor quality
        if not quality_ok or not quality_info.get('is_skin_like', True):
            user_message = 'The uploaded image is not recognized as a skin image or is of poor quality.'
            user_advice = 'Please upload a clear, focused image of the skin area requiring diagnosis.'
            category = 'Error'

        # If we have predictions, analyze confidences
        top_conf = predictions_data[0]['confidence'] if predictions_data else 0.0
        top_label = predictions_data[0]['disease'] if predictions_data else None

        # Case 2: Clear/Normal skin (dataset contains Clear_Skin)
        if top_label and top_label.lower().replace(' ', '_') in ['clear_skin', 'normal_skin'] and top_conf >= 0.60:
            user_message = 'No skin disease detected. The skin appears healthy and normal.'
            user_advice = 'Maintain good skincare habits: gentle cleansing, moisturize, and use sunscreen.'
            category = 'Clear / Healthy'

        # Case 3: Other/Unknown (low confidence)
        LOW_CONF_THRESHOLD = 0.40
        if top_conf < LOW_CONF_THRESHOLD and (quality_ok and quality_info.get('is_skin_like', True)):
            # Prepend an Other/Unknown category result
            predictions.insert(0, {
                'disease': 'Other / Unknown',
                'confidence': float(top_conf),
                'description': 'The analyzed skin image does not match known diseases in our system.',
                'symptoms': [],
                'treatment': 'Please consult a dermatologist for further diagnosis.',
                'urgency': 'Unknown',
                'prevention': '—'
            })
            if user_message is None:
                user_message = 'The analyzed skin image does not match any of the known 12 skin diseases in our system.'
                user_advice = 'Please consult a dermatologist for further diagnosis.'
                category = 'Other / Unknown'

        # Persist analysis (randomized filename)
        saved_rel = None
        try:
            ext = '.jpg'
            try:
                fmt = imghdr.what(None, h=raw)
                if fmt:
                    ext = '.' + ('jpg' if fmt == 'jpeg' else fmt)
            except Exception:
                pass
            fname = f"{uuid.uuid4().hex}{ext}"
            upload_dir = os.path.join(str(settings.MEDIA_ROOT), 'uploads')
            os.makedirs(upload_dir, exist_ok=True)
            with open(os.path.join(upload_dir, fname), 'wb') as f:
                f.write(raw)
            saved_rel = os.path.join('uploads', fname)
        except Exception as e:
            logger.warning(f"Could not save upload: {e}")

        analysis = Analysis.objects.create(
            image=saved_rel,
            original_filename=getattr(image_file, 'name', ''),
            size_bytes=len(raw),
            content_type=getattr(image_file, 'content_type', ''),
            symptoms=symptoms,
            results={'predictions': predictions},
            quality_info=quality_info,
        )

        analysis_id = analysis.id

        # Get comprehensive disease info from service
        disease_info = {}
        for pred in predictions_data:
            disease_name = pred['disease']
            disease_info[disease_name] = {
                'desc': pred['description'],
                'advice': pred['treatment'],
                'urgency': pred['urgency'],
                'symptoms': pred['symptoms'],
                'prevention': pred['prevention']
            }
        
        return JsonResponse({
            'ok': True,
            'quality_ok': quality_ok,
            'quality_info': quality_info,
            'predictions': predictions,
            'symptoms': symptoms,
            'filename': getattr(image_file, 'name', None),
            'info': disease_info,
            'analysis_id': analysis_id,
            'user_message': user_message,
            'user_advice': user_advice,
            'category': category,
        })
        
    except Exception as e:
        # Log full traceback to server logs for diagnosis
        logger.exception('Prediction failed')
        return JsonResponse({
            'ok': False,
            'error': f'Prediction failed: {str(e)}',
            'quality_ok': False,
            'predictions': [],
            'symptoms': symptoms,
            'filename': getattr(image_file, 'name', None),
        }, status=500)


@login_required
def user_profile(request: HttpRequest) -> HttpResponse:
    # Minimal profile page context
    return render(request, 'user.html', {
        'user_obj': request.user,
    })


