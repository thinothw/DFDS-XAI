import axios from 'axios';

export const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';

export const FALLBACK_MODEL_INFO = {
  model_name: 'EfficientNet-B2',
  architecture: 'EfficientNet-B2 (Dropout p=0.3 -> Linear 1408->2)',
  input_resolution: '260x260 RGB',
  decision_threshold: 0.5,
  device: 'OFFLINE',
  gradcam_target_layer: 'features.8.0',
  checkpoint_epoch: 19,
  checkpoint_phase: 2,
  metrics: {
    in_domain_accuracy: 0.96,
    in_domain_roc_auc: 0.993,
    in_domain_f1: 0.9597,
    in_domain_test_samples: 21324,
    dataset_images: 142837,
    cross_domain_fintech_auc: 0.8901,
  },
  limits: {
    max_image_mb: 50,
    max_video_mb: 500,
    max_image_pixels: 16777216,
    video_frames_sampled: 10,
    video_min_faces: 3,
    variance_flag_threshold: 0.2,
  },
};

const IMAGE_EXT_RE = /\.(jpe?g|png|webp)$/i;
const VIDEO_EXT_RE = /\.(mp4|mov|avi|mkv)$/i;

export function classifyAndValidateFile(file, limits) {
  const maxImageMb = limits?.max_image_mb ?? 50;
  const maxVideoMb = limits?.max_video_mb ?? 500;

  if (IMAGE_EXT_RE.test(file.name)) {
    if (file.size === 0) {
      return {
        mediaType: null,
        error: { codeLabel: 'VALIDATION', detail: 'Selected image file is empty (0 bytes).' },
      };
    }
    if (file.size > maxImageMb * 1024 * 1024) {
      return {
        mediaType: null,
        error: {
          codeLabel: 'PAYLOAD LIMIT',
          detail: `Image exceeds maximum allowed size of ${maxImageMb} MB.`,
        },
      };
    }
    return { mediaType: 'image', error: null };
  }

  if (VIDEO_EXT_RE.test(file.name)) {
    if (file.size === 0) {
      return {
        mediaType: null,
        error: { codeLabel: 'VALIDATION', detail: 'Selected video file is empty (0 bytes).' },
      };
    }
    if (file.size > maxVideoMb * 1024 * 1024) {
      return {
        mediaType: null,
        error: {
          codeLabel: 'PAYLOAD LIMIT',
          detail: `Video exceeds maximum allowed size of ${maxVideoMb} MB.`,
        },
      };
    }
    return { mediaType: 'video', error: null };
  }

  return {
    mediaType: null,
    error: {
      codeLabel: 'UNSUPPORTED FORMAT',
      detail: 'Allowed formats: JPG, JPEG, PNG, WEBP (image) or MP4, MOV, AVI, MKV (video).',
    },
  };
}

const api = axios.create({
  baseURL: API_BASE,
});

function extractRequestId(headers, data) {
  return (
    data?.request_id ||
    headers?.['x-request-id'] ||
    headers?.['X-Request-ID'] ||
    null
  );
}

export function normalizeApiError(err) {
  if (err?.code === 'ECONNABORTED') {
    return {
      status: 408,
      codeLabel: 'TIMEOUT',
      detail: 'Inference request timed out before completion. Verify hardware load and retry.',
      requestId: null,
    };
  }

  if (!err?.response) {
    return {
      status: 0,
      codeLabel: 'NETWORK',
      detail: `Cannot reach inference engine at ${API_BASE}. Ensure the FastAPI backend is running.`,
      requestId: null,
    };
  }

  const { status, data, headers } = err.response;
  const serverDetail = typeof data?.detail === 'string' && data.detail.trim() ? data.detail.trim() : null;
  const requestId = extractRequestId(headers, data);

  const fallbackByStatus = {
    400: 'No qualifying face detected. Submit a clear, unobstructed frontal face.',
    413: 'Uploaded file exceeds the maximum allowed server payload limit.',
    415: 'Unsupported media format or invalid magic-byte file signature.',
    422: 'Media stream could not be decoded, exceeded pixel bounds, or lacked sufficient valid faces.',
    503: 'Model checkpoint is not loaded on the inference server.',
  };

  return {
    status,
    codeLabel: `HTTP ${status}`,
    detail: serverDetail || fallbackByStatus[status] || `Inference failed with HTTP status ${status}.`,
    requestId,
  };
}

export async function fetchHealth() {
  try {
    const res = await api.get('/health', { timeout: 6000 });
    return res.data;
  } catch (err) {
    throw normalizeApiError(err);
  }
}

export async function fetchModelInfo() {
  try {
    const res = await api.get('/model-info', { timeout: 6000 });
    return res.data;
  } catch (err) {
    throw normalizeApiError(err);
  }
}

export async function predictImage(file, onUploadProgress) {
  const formData = new FormData();
  formData.append('file', file);

  try {
    const res = await api.post('/predict/image', formData, {
      timeout: 120000,
      onUploadProgress,
    });
    return {
      data: res.data,
      requestId: extractRequestId(res.headers, res.data),
    };
  } catch (err) {
    throw normalizeApiError(err);
  }
}

export async function predictVideo(file, onUploadProgress) {
  const formData = new FormData();
  formData.append('file', file);

  try {
    const res = await api.post('/predict/video', formData, {
      timeout: 300000,
      onUploadProgress,
    });
    return {
      data: res.data,
      requestId: extractRequestId(res.headers, res.data),
    };
  } catch (err) {
    throw normalizeApiError(err);
  }
}
