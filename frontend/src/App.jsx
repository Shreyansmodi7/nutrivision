import { useState, useRef, useCallback, useEffect } from 'react'
import './index.css'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:5001/api'

// ============ Header Component ============
function Header() {
  return (
    <header className="header">
      <div className="header-inner">
        <div className="logo">
          <div className="logo-icon">🍽️</div>
          <div>
            <div className="logo-text">NutriVision</div>
          </div>
          <span className="logo-badge">AI Research</span>
        </div>
        <div className="header-meta">
          <span>🧠 Transfer Learning + Hybrid Estimation</span>
          <span>📊 Research MVP</span>
        </div>
      </div>
    </header>
  )
}

// ============ Loading Spinner Component ============
function LoadingSpinner() {
  const [step, setStep] = useState(0)

  useEffect(() => {
    const timers = [
      setTimeout(() => setStep(1), 800),
      setTimeout(() => setStep(2), 2000),
      setTimeout(() => setStep(3), 3500),
    ]
    return () => timers.forEach(clearTimeout)
  }, [])

  const steps = [
    { label: 'Preprocessing image (224×224)', icon: '🖼️' },
    { label: 'Running CNN classification', icon: '🧠' },
    { label: 'Analyzing nutritional content', icon: '📊' },
    { label: 'Generating recommendations', icon: '✅' },
  ]

  return (
    <div className="loading-overlay">
      <div className="loading-spinner"></div>
      <div className="loading-text">Analyzing Your Food</div>
      <div className="loading-subtext">Running CNN model inference...</div>
      <div className="loading-steps">
        {steps.map((s, i) => (
          <div
            key={i}
            className={`loading-step ${i < step ? 'done' : i === step ? 'active' : ''}`}
          >
            <div className="loading-step-icon">
              {i < step ? '✓' : s.icon}
            </div>
            {s.label}
          </div>
        ))}
      </div>
    </div>
  )
}

// ============ Camera Capture Component ============
function CameraCapture({ onCapture, onClose }) {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const streamRef = useRef(null)
  const [snapped, setSnapped] = useState(false)
  const [snapDataUrl, setSnapDataUrl] = useState(null)
  const [cameraError, setCameraError] = useState(null)
  const [facingMode, setFacingMode] = useState('environment')

  const startCamera = useCallback(async (facing) => {
    // Stop any existing stream first
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(t => t.stop())
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 } },
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
      }
    } catch (err) {
      setCameraError(`Camera access denied or not available: ${err.message}`)
    }
  }, [])

  useEffect(() => {
    startCamera(facingMode)
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach(t => t.stop())
      }
    }
  }, [facingMode, startCamera])

  const handleSnap = () => {
    const video = videoRef.current
    const canvas = canvasRef.current
    if (!video || !canvas) return
    canvas.width = video.videoWidth || 640
    canvas.height = video.videoHeight || 480
    const ctx = canvas.getContext('2d')
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
    const dataUrl = canvas.toDataURL('image/jpeg', 0.92)
    setSnapDataUrl(dataUrl)
    setSnapped(true)
    // Pause stream while reviewing
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(t => (t.enabled = false))
    }
  }

  const handleRetake = () => {
    setSnapped(false)
    setSnapDataUrl(null)
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(t => (t.enabled = true))
    }
  }

  const handleUse = () => {
    const canvas = canvasRef.current
    canvas.toBlob(
      (blob) => {
        const file = new File([blob], `camera_snap_${Date.now()}.jpg`, { type: 'image/jpeg' })
        onCapture(file)
        onClose()
      },
      'image/jpeg',
      0.92
    )
  }

  const flipCamera = () => {
    setFacingMode(f => (f === 'environment' ? 'user' : 'environment'))
  }

  return (
    <div className="camera-modal" onClick={(e) => e.target === e.currentTarget && onClose()}>
      <div className="camera-modal-inner">
        <div className="camera-header">
          <span className="camera-title">📷 Take a Photo</span>
          <button className="camera-close-btn" onClick={onClose}>✕</button>
        </div>

        {cameraError ? (
          <div className="camera-error">
            <div className="camera-error-icon">🚫</div>
            <div className="camera-error-text">{cameraError}</div>
            <div className="camera-error-hint">Allow camera permission and reload, or use file upload instead.</div>
          </div>
        ) : (
          <>
            <div className="camera-viewport">
              {snapped ? (
                <img src={snapDataUrl} alt="Captured" className="camera-snap-preview" />
              ) : (
                <video
                  ref={videoRef}
                  className="camera-video"
                  autoPlay
                  playsInline
                  muted
                />
              )}
              {!snapped && <div className="camera-frame-overlay" />}
            </div>
            <canvas ref={canvasRef} style={{ display: 'none' }} />

            <div className="camera-controls">
              {snapped ? (
                <>
                  <button className="camera-btn secondary" onClick={handleRetake}>
                    🔄 Retake
                  </button>
                  <button className="camera-btn primary" onClick={handleUse}>
                    ✅ Use Photo
                  </button>
                </>
              ) : (
                <>
                  <button className="camera-btn icon-btn" onClick={flipCamera} title="Flip camera">
                    🔁
                  </button>
                  <button className="camera-snap-btn" onClick={handleSnap}>
                    <span className="snap-ring" />
                  </button>
                  <button className="camera-btn icon-btn" onClick={onClose} title="Cancel">
                    ✕
                  </button>
                </>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  )
}

// ============ Image Upload Component ============
function ImageUpload({ onAnalyze }) {
  const [preview, setPreview] = useState(null)
  const [file, setFile] = useState(null)
  const [dragover, setDragover] = useState(false)
  const [activeTab, setActiveTab] = useState('file') // 'file' | 'camera'
  const [showCamera, setShowCamera] = useState(false)
  const fileInput = useRef(null)

  const handleFile = useCallback((f) => {
    if (!f) return
    setFile(f)
    const reader = new FileReader()
    reader.onload = (e) => setPreview(e.target.result)
    reader.readAsDataURL(f)
  }, [])

  const handleDrop = useCallback((e) => {
    e.preventDefault()
    setDragover(false)
    const f = e.dataTransfer.files[0]
    if (f && f.type.startsWith('image/')) handleFile(f)
  }, [handleFile])

  const handleDragOver = useCallback((e) => {
    e.preventDefault()
    setDragover(true)
  }, [])

  const handleDragLeave = useCallback(() => setDragover(false), [])

  const clearImage = () => {
    setPreview(null)
    setFile(null)
    if (fileInput.current) fileInput.current.value = ''
  }

  const handleCameraCapture = (capturedFile) => {
    handleFile(capturedFile)
    setActiveTab('file')
  }

  return (
    <div className="upload-section">
      <h1 className="upload-title">
        Analyze Your <span className="gradient-text">Food's Nutrition</span>
      </h1>
      <p className="upload-subtitle">
        Upload a photo or take one with your camera — our AI-powered CNN will analyze
        calories, nutritional value, oil content, and classify it as healthy or unhealthy.
      </p>

      {/* Mode tabs */}
      <div className="upload-mode-tabs">
        <button
          className={`mode-tab ${activeTab === 'file' ? 'active' : ''}`}
          onClick={() => setActiveTab('file')}
        >
          📂 Upload File
        </button>
        <button
          className={`mode-tab ${activeTab === 'camera' ? 'active' : ''}`}
          onClick={() => { setActiveTab('camera'); setShowCamera(true) }}
        >
          📷 Use Camera
        </button>
      </div>

      <div
        className={`upload-zone ${dragover ? 'dragover' : ''} ${preview ? 'has-preview' : ''}`}
        onClick={() => !preview && activeTab === 'file' && fileInput.current?.click()}
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
      >
        {preview ? (
          <div className="image-preview-container">
            <img src={preview} alt="Food preview" className="image-preview" />
            <span className="preview-badge">Ready to analyze</span>
            <button className="remove-image" onClick={(e) => { e.stopPropagation(); clearImage() }}>×</button>
          </div>
        ) : (
          <>
            <div className="upload-icon">{activeTab === 'camera' ? '📷' : '📸'}</div>
            <div className="upload-label">
              {activeTab === 'camera' ? 'Click "Use Camera" above to snap a photo' : 'Drop your food image here'}
            </div>
            <div className="upload-hint">
              {activeTab === 'file' ? 'or click to browse • JPG, PNG, WebP supported' : 'or switch to Upload File tab to browse'}
            </div>
          </>
        )}
        <input
          ref={fileInput}
          type="file"
          accept="image/jpeg,image/png,image/webp,image/bmp"
          className="upload-input"
          onChange={(e) => handleFile(e.target.files[0])}
        />
      </div>

      {preview && (
        <button
          className="analyze-btn"
          onClick={() => onAnalyze(file)}
        >
          <span>🔬</span>
          Analyze Nutrition
        </button>
      )}

      {showCamera && (
        <CameraCapture
          onCapture={handleCameraCapture}
          onClose={() => { setShowCamera(false); setActiveTab('file') }}
        />
      )}
    </div>
  )
}

// ============ Calorie Gauge Component ============
function CalorieGauge({ calories, dailyPct }) {
  const radius = 75
  const circumference = 2 * Math.PI * radius
  const pct = Math.min(dailyPct, 100)
  const offset = circumference - (pct / 100) * circumference

  return (
    <div className="calorie-gauge">
      <div className="gauge-circle">
        <svg className="gauge-svg" viewBox="0 0 180 180">
          <defs>
            <linearGradient id="gaugeGradient" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#6366f1" />
              <stop offset="50%" stopColor="#a855f7" />
              <stop offset="100%" stopColor="#ec4899" />
            </linearGradient>
          </defs>
          <circle className="gauge-bg" cx="90" cy="90" r={radius} />
          <circle
            className="gauge-fill"
            cx="90" cy="90" r={radius}
            strokeDasharray={circumference}
            strokeDashoffset={offset}
          />
        </svg>
        <div className="gauge-center">
          <div className="gauge-value">{Math.round(calories)}</div>
          <div className="gauge-unit">Calories</div>
        </div>
      </div>
      <div className="gauge-daily">{dailyPct}% of daily intake</div>
    </div>
  )
}

// ============ Macronutrient Bars Component ============
function MacroBars({ nutrition, dailyPct }) {
  const macros = [
    { name: 'Protein', grams: nutrition.protein_g, daily: dailyPct.protein_pct, color: '#06b6d4', pct: nutrition.protein_calories_pct },
    { name: 'Carbs', grams: nutrition.carbs_g, daily: dailyPct.carbs_pct, color: '#eab308', pct: nutrition.carbs_calories_pct },
    { name: 'Fat', grams: nutrition.fat_g, daily: dailyPct.fat_pct, color: '#f97316', pct: nutrition.fat_calories_pct },
    { name: 'Fiber', grams: nutrition.fiber_g, daily: dailyPct.fiber_pct, color: '#22c55e', pct: 0 },
  ]

  return (
    <div className="macro-list">
      {macros.map((m) => (
        <div className="macro-item" key={m.name}>
          <div className="macro-header">
            <span className="macro-name">
              <span className="macro-dot" style={{ backgroundColor: m.color }}></span>
              {m.name}
            </span>
            <div className="macro-values">
              <span className="macro-grams">{m.grams}g</span>
              <span className="macro-daily">({m.daily}% DV)</span>
            </div>
          </div>
          <div className="macro-bar-track">
            <div
              className="macro-bar-fill"
              style={{
                width: `${Math.min(m.daily, 100)}%`,
                backgroundColor: m.color,
              }}
            ></div>
          </div>
        </div>
      ))}
    </div>
  )
}

// ============ Oil Content Display ============
function OilContent({ oil }) {
  return (
    <div className="oil-meter">
      <div className="oil-level-display">
        <div className="oil-level-label" style={{ color: oil.oil_level_color }}>
          {oil.oil_level}
        </div>
        <div className="oil-grams">{oil.estimated_oil_grams}g estimated oil</div>
        <div className="uncertainty-chip" style={{ borderColor: oil.uncertainty_color, color: oil.uncertainty_color }}>
          {oil.uncertainty_label} ({(oil.uncertainty_score * 100).toFixed(0)}% consistency)
        </div>
      </div>
      <div className="oil-details">
        <div className="oil-detail-item">
          <div className="oil-detail-value">{oil.oil_calorie_percentage}%</div>
          <div className="oil-detail-label">Oil calories</div>
        </div>
        <div className="oil-detail-item">
          <div className="oil-detail-value">{oil.cooking_oil_factor}%</div>
          <div className="oil-detail-label">Cook method factor</div>
        </div>
        <div className="oil-detail-item">
          <div className="oil-detail-value">{oil.cooking_method.replace(/_/g, ' ')}</div>
          <div className="oil-detail-label">Cooking method</div>
        </div>
        <div className="oil-detail-item">
          <div className="oil-detail-value">{(oil.image_analysis?.visual_oil_score * 100).toFixed(0)}%</div>
          <div className="oil-detail-label">Visual oil score</div>
        </div>
      </div>
    </div>
  )
}

// ============ Methodology Card ============
function MethodologyCard({ prediction, oil, meta }) {
  return (
    <div className="card methodology-card">
      <div className="card-title">
        <span className="card-title-icon">🧾</span>
        How This Was Computed
      </div>
      <div className="method-grid">
        <div className="method-item">
          <div className="method-label">Classifier</div>
          <div className="method-value">{prediction.model_type}</div>
        </div>
        <div className="method-item">
          <div className="method-label">Model Version</div>
          <div className="method-value">{meta?.model_version || 'N/A'}</div>
        </div>
        <div className="method-item">
          <div className="method-label">Oil Method</div>
          <div className="method-value">{oil.analysis_method}</div>
        </div>
        <div className="method-item">
          <div className="method-label">Estimation Version</div>
          <div className="method-value">{meta?.estimation_version || 'N/A'}</div>
        </div>
      </div>
      <div className="method-list">
        {(meta?.methodology || []).map((m, idx) => (
          <div key={idx} className="method-line">{m}</div>
        ))}
      </div>
    </div>
  )
}

// ============ Health Classification Display ============
function HealthBadge({ health }) {
  const cls = health.classification.toLowerCase()
  return (
    <div className="health-badge-container">
      <div className={`health-badge ${cls}`}>
        <div className="health-emoji">{health.emoji}</div>
        <div className="health-info">
          <div className="health-label">{health.classification}</div>
          <div className="health-score">
            Health score: {health.score} / {health.max_score}
          </div>
          <div className="health-factors">
            {health.positive_factors.map((f, i) => (
              <span key={i} className="factor-pill positive">✓ {f}</span>
            ))}
            {health.concern_factors.map((f, i) => (
              <span key={i} className="factor-pill negative">⚠ {f}</span>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}

// ============ Portion Control Component ============
function PortionControl({ portion }) {
  return (
    <div className="card portion-card">
      <div className="card-title">
        <span className="card-title-icon">🍽️</span>
        Portion Control
      </div>

      <div className="portion-comparison">
        <div className="portion-box current">
          <div className="portion-box-label">Current</div>
          <div className="portion-box-value">{portion.current_serving_g}g</div>
          <div className="portion-box-unit">{portion.current_calories} kcal</div>
        </div>
        <div className="portion-arrow">→</div>
        <div className="portion-box suggested">
          <div className="portion-box-label">Suggested</div>
          <div className="portion-box-value">{portion.suggested_serving_g}g</div>
          <div className="portion-box-unit">{portion.suggested_calories} kcal</div>
        </div>
      </div>

      {portion.calorie_savings > 0 && (
        <div className="portion-savings">
          <div className="savings-value">Save {portion.calorie_savings} kcal</div>
          <div className="savings-label">by adjusting portion size</div>
        </div>
      )}

      <div className="recommendations-list">
        {portion.recommendations.map((rec, i) => (
          <div key={i} className="recommendation-item">
            <span className="recommendation-icon">
              {portion.portion_control_helpful ? '💡' : '✅'}
            </span>
            {rec}
          </div>
        ))}
      </div>
    </div>
  )
}

// ============ Top Predictions Component ============
function TopPredictions({ predictions }) {
  return (
    <div className="card">
      <div className="card-title">
        <span className="card-title-icon">🎯</span>
        Top Predictions
      </div>
      <div className="predictions-list">
        {predictions.map((p, i) => (
          <div key={i} className="prediction-item">
            <span className="prediction-rank">{i + 1}</span>
            <span className="prediction-name">{p.food_name}</span>
            <span className="prediction-conf">{p.confidence.toFixed(1)}%</span>
          </div>
        ))}
      </div>
    </div>
  )
}

// ============ Nutrition Dashboard ============
function NutritionDashboard({ result, imageUrl, onBack }) {
  const {
    prediction,
    nutrition,
    oil_analysis,
    health_classification,
    portion_recommendation,
    daily_value_percentages,
    meta,
  } = result

  const downloadReport = () => {
    const report = {
      generated_at: new Date().toISOString(),
      ...result,
    }
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `nutrivision_report_${Date.now()}.json`
    link.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="results-section">
      <div className="results-header">
        <h2 className="results-title">📊 Nutrition Analysis Report</h2>
        <div className="results-actions">
          <button className="back-btn" onClick={downloadReport}>
            ⬇ Download JSON
          </button>
          <button className="back-btn" onClick={onBack}>
            ← Analyze Another
          </button>
        </div>
      </div>

      {/* Food Detection Card */}
      <div className="food-detection-card">
        {imageUrl && <img src={imageUrl} alt="Analyzed food" className="food-image-thumb" />}
        <div className="food-info">
          <div className="food-name">{prediction.food_name}</div>
          <div className="confidence-bar">
            <span className="confidence-label">Confidence</span>
            <div className="confidence-track">
              <div
                className="confidence-fill"
                style={{ width: `${prediction.confidence}%` }}
              ></div>
            </div>
            <span className="confidence-value">{prediction.confidence.toFixed(1)}%</span>
          </div>
          <div className="model-badge">
            🧠 {prediction.model_type} • Input: {prediction.input_shape}
          </div>
          <div className="meta-chips">
            <span className="meta-chip">Model v{meta?.model_version || 'N/A'}</span>
            <span className="meta-chip">Estimate v{meta?.estimation_version || 'N/A'}</span>
          </div>
          {prediction.low_confidence && (
            <div className="low-confidence-warning">
              ⚠ {prediction.confidence_note}
            </div>
          )}
        </div>
      </div>

      {/* Health Classification */}
      <HealthBadge health={health_classification} />

      {/* Main Dashboard Grid */}
      <div className="dashboard-grid">
        {/* Calorie Card */}
        <div className="card">
          <div className="card-title">
            <span className="card-title-icon">🔥</span>
            Calorie Count
          </div>
          <CalorieGauge
            calories={nutrition.calories}
            dailyPct={daily_value_percentages.calories_pct}
          />
        </div>

        {/* Macronutrients Card */}
        <div className="card">
          <div className="card-title">
            <span className="card-title-icon">📊</span>
            Macronutrients
          </div>
          <MacroBars nutrition={nutrition} dailyPct={daily_value_percentages} />
        </div>

        {/* Oil Content Card */}
        <div className="card">
          <div className="card-title">
            <span className="card-title-icon">🛢️</span>
            Oil Content Analysis
          </div>
          <OilContent oil={oil_analysis} />
        </div>

        {/* Top Predictions Card */}
        <TopPredictions predictions={prediction.top_predictions} />
      </div>

      {/* Explainability */}
      <MethodologyCard prediction={prediction} oil={oil_analysis} meta={meta} />

      {/* Portion Control */}
      <PortionControl portion={portion_recommendation} />

      <div className="disclaimer-box">
        {meta?.disclaimer}
      </div>
    </div>
  )
}

// ============ Error Display ============
function ErrorDisplay({ message, onRetry }) {
  return (
    <div className="error-card">
      <div className="error-icon">⚠️</div>
      <div className="error-title">Analysis Failed</div>
      <div className="error-message">{message}</div>
      <button className="retry-btn" onClick={onRetry}>Try Again</button>
    </div>
  )
}

// ============ Main App Component ============
function App() {
  const [state, setState] = useState('upload') // upload, loading, results, error
  const [result, setResult] = useState(null)
  const [imageUrl, setImageUrl] = useState(null)
  const [error, setError] = useState('')

  const handleAnalyze = async (file) => {
    setState('loading')
    setError('')

    // Create preview URL
    const url = URL.createObjectURL(file)
    setImageUrl(url)

    // Build form data
    const formData = new FormData()
    formData.append('image', file)

    try {
      const res = await fetch(`${API_URL}/analyze`, {
        method: 'POST',
        body: formData,
      })

      const data = await res.json()

      if (data.status === 'ok') {
        setResult(data)
        setState('results')
      } else {
        setError(data.message || 'Analysis failed')
        setState('error')
      }
    } catch (err) {
      setError(`Could not connect to the server. Make sure the backend is running on port 5001. Error: ${err.message}`)
      setState('error')
    }
  }

  const handleBack = () => {
    setState('upload')
    setResult(null)
    setImageUrl(null)
    setError('')
  }

  return (
    <>
      <div className="bg-grid"></div>
      <Header />
      <main className="main-content">
        {state === 'upload' && <ImageUpload onAnalyze={handleAnalyze} />}
        {state === 'loading' && <LoadingSpinner />}
        {state === 'results' && result && (
          <NutritionDashboard result={result} imageUrl={imageUrl} onBack={handleBack} />
        )}
        {state === 'error' && <ErrorDisplay message={error} onRetry={handleBack} />}
      </main>
      <footer className="footer">
        NutriVision AI • Research Project • Built with Transfer Learning + React
      </footer>
    </>
  )
}

export default App
