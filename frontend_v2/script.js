const imageInput = document.getElementById('imageInput');
const uploadBtn = document.getElementById('uploadBtn');
const fileName = document.getElementById('fileName');
const previewSection = document.getElementById('previewSection');
const imagePreview = document.getElementById('imagePreview');
const analyzeBtn = document.getElementById('analyzeBtn');
const loading = document.getElementById('loading');
const results = document.getElementById('results');
const newAnalysisBtn = document.getElementById('newAnalysisBtn');

const API_URL = 'http://localhost:5000/api';

let selectedFile = null;

// Upload button click
uploadBtn.addEventListener('click', () => {
    imageInput.click();
});

// Image selection
imageInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        selectedFile = file;
        fileName.textContent = `Selected: ${file.name}`;

        // Preview image
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.innerHTML = `<img src="${e.target.result}" alt="Preview">`;
            previewSection.style.display = 'block';
            results.style.display = 'none';

            // Smooth scroll to preview
            setTimeout(() => {
                previewSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            }, 100);
        };
        reader.readAsDataURL(file);
    }
});

// Analyze button click
analyzeBtn.addEventListener('click', async () => {
    if (!selectedFile) {
        alert('Please select an image first!');
        return;
    }

    await analyzeImage();
});

// Analyze image function
async function analyzeImage() {
    const formData = new FormData();
    formData.append('image', selectedFile);

    // Hide preview and results, show loading
    previewSection.style.display = 'none';
    results.style.display = 'none';
    loading.style.display = 'block';

    // Animate loading steps
    animateLoadingSteps();

    try {
        const response = await fetch(`${API_URL}/predict`, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error('Failed to analyze image');
        }

        const data = await response.json();

        // Wait a bit for loading animation
        await new Promise(resolve => setTimeout(resolve, 1500));

        displayResults(data);

    } catch (error) {
        console.error('Error:', error);
        alert('Error analyzing image: ' + error.message);
        previewSection.style.display = 'block';
    } finally {
        loading.style.display = 'none';
    }
}

// Animate loading steps
function animateLoadingSteps() {
    const steps = document.querySelectorAll('.step');
    steps.forEach(step => step.classList.remove('active'));

    let currentStep = 0;
    const interval = setInterval(() => {
        if (currentStep < steps.length) {
            steps[currentStep].classList.add('active');
            currentStep++;
        } else {
            clearInterval(interval);
        }
    }, 500);
}

// Display results
function displayResults(data) {
    // Display caption
    const captionElement = document.getElementById('caption');
    if (data.caption_status === 'success') {
        captionElement.textContent = data.caption;
        captionElement.style.color = 'var(--text)';
    } else {
        captionElement.textContent = '⚠️ ' + data.caption;
        captionElement.style.color = '#ef4444';
    }

    // Display action
    const primaryAction = document.getElementById('primaryAction');
    const confidenceValue = document.getElementById('confidenceValue');
    const confidenceFill = document.getElementById('confidenceFill');

    if (data.action_status === 'success') {
        primaryAction.textContent = data.action.action;
        const confidence = data.action.confidence * 100;
        confidenceValue.textContent = `${confidence.toFixed(1)}%`;

        // Animate confidence bar
        setTimeout(() => {
            confidenceFill.style.width = `${confidence}%`;
        }, 100);

        // Display top predictions
        const actionPredictions = document.getElementById('actionPredictions');
        actionPredictions.innerHTML = data.action.all_predictions.slice(0, 5).map((pred, index) => {
            const confidence = pred.confidence * 100;
            return `
                <div class="prediction-item" style="animation-delay: ${index * 0.1}s">
                    <div class="prediction-rank">${index + 1}</div>
                    <div class="prediction-info">
                        <div class="prediction-action">${pred.action}</div>
                        <div class="prediction-bar">
                            <div class="prediction-bar-fill" style="width: ${confidence}%"></div>
                        </div>
                    </div>
                    <div class="prediction-confidence">${confidence.toFixed(1)}%</div>
                </div>
            `;
        }).join('');

        // Animate prediction bars
        setTimeout(() => {
            document.querySelectorAll('.prediction-bar-fill').forEach((bar, index) => {
                setTimeout(() => {
                    bar.style.width = data.action.all_predictions[index].confidence * 100 + '%';
                }, index * 100);
            });
        }, 300);
    } else {
        primaryAction.textContent = data.action.action;
        primaryAction.style.background = '#ef4444';
        primaryAction.style['-webkit-background-clip'] = 'text';
        confidenceValue.textContent = '0%';
        confidenceFill.style.width = '0%';
        document.getElementById('actionPredictions').innerHTML = '<p style="color: var(--text-dim)">No predictions available</p>';
    }

    // Show results with animation
    results.style.display = 'block';
    setTimeout(() => {
        results.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 100);
}

// New analysis button
newAnalysisBtn.addEventListener('click', () => {
    selectedFile = null;
    fileName.textContent = '';
    imagePreview.innerHTML = '';
    previewSection.style.display = 'none';
    results.style.display = 'none';
    imageInput.value = '';

    // Scroll to top
    window.scrollTo({ top: 0, behavior: 'smooth' });
});

// Drag and drop support
const uploadCard = document.querySelector('.upload-card');

uploadCard.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadCard.style.borderColor = 'var(--primary)';
    uploadCard.style.transform = 'translateY(-5px)';
});

uploadCard.addEventListener('dragleave', () => {
    uploadCard.style.borderColor = 'var(--border)';
    uploadCard.style.transform = 'translateY(0)';
});

uploadCard.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadCard.style.borderColor = 'var(--border)';
    uploadCard.style.transform = 'translateY(0)';

    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        selectedFile = file;
        fileName.textContent = `Selected: ${file.name}`;

        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.innerHTML = `<img src="${e.target.result}" alt="Preview">`;
            previewSection.style.display = 'block';
            results.style.display = 'none';
        };
        reader.readAsDataURL(file);
    }
});