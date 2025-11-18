// Local API configuration (Flask server)
const LOCAL_API_PORT = window.localStorage.getItem('localApiPort') || '5000';
// Always use relative URL when served from Flask (same origin), fallback to absolute URL
function getApiUrl() {
    const origin = window.location.origin;
    const port = origin.split(':').pop();
    // If we're on the same port or localhost/127.0.0.1, use relative URL
    if (port === LOCAL_API_PORT || origin.includes('127.0.0.1') || origin.includes('localhost')) {
        return '/predict_group';
    }
    return `http://127.0.0.1:${LOCAL_API_PORT}/predict_group`;
}
const LOCAL_API_URL = getApiUrl();
const SENSITIVITY_STORAGE_KEY = 'detectionSensitivity';

const sensitivityLabels = {
    strict: 'Strict (fewest false positives)',
    balanced: 'Balanced',
    sensitive: 'Sensitive (detect more faces)'
};

// DOM elements
const uploadArea = document.getElementById('uploadArea');
const imageInput = document.getElementById('imageInput');
const imagePreview = document.getElementById('imagePreview');
const previewImg = document.getElementById('previewImg');
const removeImage = document.getElementById('removeImage');
const analyzeBtn = document.getElementById('analyzeBtn');
const loading = document.getElementById('loading');
const results = document.getElementById('results');
const resultsContent = document.getElementById('resultsContent');
const error = document.getElementById('error');
const errorMessage = document.getElementById('errorMessage');
const sensitivitySelect = document.getElementById('sensitivitySelect');

let selectedFile = null;
let currentSensitivity = window.localStorage.getItem(SENSITIVITY_STORAGE_KEY) || 'balanced';

// Event listeners
uploadArea.addEventListener('click', () => imageInput.click());
uploadArea.addEventListener('dragover', handleDragOver);
uploadArea.addEventListener('dragleave', handleDragLeave);
uploadArea.addEventListener('drop', handleDrop);
imageInput.addEventListener('change', handleFileSelect);
removeImage.addEventListener('click', removeSelectedImage);
analyzeBtn.addEventListener('click', analyzeImage);

if (sensitivitySelect) {
    if (!sensitivityLabels[currentSensitivity]) {
        currentSensitivity = 'balanced';
    }
    sensitivitySelect.value = currentSensitivity;
    sensitivitySelect.addEventListener('change', (e) => {
        currentSensitivity = e.target.value;
        if (!sensitivityLabels[currentSensitivity]) {
            currentSensitivity = 'balanced';
        }
        window.localStorage.setItem(SENSITIVITY_STORAGE_KEY, currentSensitivity);
    });
}

// Drag and drop handlers
function handleDragOver(e) {
    e.preventDefault();
    uploadArea.classList.add('dragover');
}

function handleDragLeave(e) {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
}

function handleDrop(e) {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFile(files[0]);
    }
}

// File selection handler
function handleFileSelect(e) {
    const file = e.target.files[0];
    if (file) {
        handleFile(file);
    }
}

// Handle file selection
function handleFile(file) {
    const isImage = file.type.startsWith('image/');
    const isPDF = file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf');
    
    if (!isImage && !isPDF) {
        showError('Please select a valid image or PDF file.');
        return;
    }

    selectedFile = file;
    
    // Create preview
    if (isImage) {
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImg.src = e.target.result;
            imagePreview.style.display = 'block';
            uploadArea.style.display = 'none';
            analyzeBtn.disabled = false;
            hideError();
            hideResults();
        };
        reader.readAsDataURL(file);
    } else if (isPDF) {
        // For PDFs, show a placeholder
        previewImg.src = 'data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMjAwIiBoZWlnaHQ9IjIwMCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj48cmVjdCB3aWR0aD0iMjAwIiBoZWlnaHQ9IjIwMCIgZmlsbD0iI2YwZjBmMCIvPjx0ZXh0IHg9IjUwJSIgeT0iNTAlIiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMTgiIGZpbGw9IiM2NjYiIHRleHQtYW5jaG9yPSJtaWRkbGUiIGR5PSIuM2VtIj5QREYgRmlsZTwvdGV4dD48L3N2Zz4=';
        imagePreview.style.display = 'block';
        uploadArea.style.display = 'none';
        analyzeBtn.disabled = false;
        hideError();
        hideResults();
    }
}

// Remove selected image
function removeSelectedImage() {
    selectedFile = null;
    imageInput.value = '';
    imagePreview.style.display = 'none';
    uploadArea.style.display = 'block';
    analyzeBtn.disabled = true;
    hideError();
    hideResults();
}

// Convert image to base64
function imageToBase64(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result.split(',')[1]);
        reader.onerror = reject;
        reader.readAsDataURL(file);
    });
}

// Analyze image with local FairFace API (group detection)
async function analyzeImage() {
    if (!selectedFile) {
        showError('Please select an image first.');
        return;
    }

    showLoading();
    hideError();
    hideResults();

    try {
        const formData = new FormData();
        formData.append('image', selectedFile);
        formData.append('sensitivity', currentSensitivity);

        console.log('Sending request to:', LOCAL_API_URL);
        console.log('Current origin:', window.location.origin);
        
        const response = await fetch(LOCAL_API_URL, {
            method: 'POST',
            body: formData,
            cache: 'no-store'
        });
        
        console.log('Response status:', response.status);

        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(errorData.error || 'Local API error');
        }

        const data = await response.json();
        displayGroupResults(data);

    } catch (err) {
        console.error('Error analyzing image:', err);
        showError(`Failed to analyze image: ${err.message}`);
    } finally {
        hideLoading();
    }
}

// Display group results
function displayGroupResults(data) {
    if (data.error) {
        showError(data.error);
        return;
    }

    const people = data.people || [];
    const total = people.length;

    if (total === 0) {
        resultsContent.innerHTML = '<pre>No people detected</pre>';
        results.style.display = 'block';
        return;
    }

    // Group people by race
    const groups = new Map();
    people.forEach((p, idx) => {
        const race = p?.predicted_race ?? 'Unknown';
        const conf = ((p?.confidence ?? 0) * 100).toFixed(1);
        if (!groups.has(race)) {
            groups.set(race, []);
        }
        groups.get(race).push({ idx: idx + 1, race, conf });
    });

    // Sort races alphabetically (Unknown first)
    const sortedRaces = Array.from(groups.keys()).sort((a, b) => {
        if (a === 'Unknown') return -1;
        if (b === 'Unknown') return 1;
        return a.localeCompare(b);
    });

    const sensitivityDescription = sensitivityLabels[currentSensitivity] || sensitivityLabels.balanced;
    const lines = [
        `Total people detected: ${total}`,
        `Detection sensitivity: ${sensitivityDescription}`,
        '',
        'Race breakdown:'
    ];
    sortedRaces.forEach((race) => {
        const entries = groups.get(race) || [];
        lines.push(`- ${race}: ${entries.length}`);
    });

    lines.push('', 'All detected people (sorted by race):');
    sortedRaces.forEach((race) => {
        const entries = groups.get(race) || [];
        entries.forEach((entry) => {
            lines.push(`${entry.idx}. Person ${entry.idx}: ${race} (${entry.conf}% confidence)`);
        });
    });

    resultsContent.innerHTML = `<pre>${lines.join('\n')}</pre>`;
    results.style.display = 'block';
}

// Format analysis text for better display
function formatAnalysis(text) {
    // Convert the analysis text to HTML with proper formatting
    let formatted = text
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>') // Bold text
        .replace(/\*(.*?)\*/g, '<em>$1</em>') // Italic text
        .replace(/\n\n/g, '</p><p>') // Paragraph breaks
        .replace(/\n/g, '<br>') // Line breaks
        .replace(/^/, '<p>') // Start with paragraph
        .replace(/$/, '</p>'); // End with paragraph
    
    // Convert numbered lists
    formatted = formatted.replace(/(\d+\.\s+.*?)(?=\d+\.|$)/gs, '<li>$1</li>');
    formatted = formatted.replace(/(<li>.*<\/li>)/s, '<ol>$1</ol>');
    
    // Convert bullet points
    formatted = formatted.replace(/([-•]\s+.*?)(?=[-•]|$)/gs, '<li>$1</li>');
    formatted = formatted.replace(/(<li>.*<\/li>)/s, '<ul>$1</ul>');
    
    return formatted;
}

// Show loading state
function showLoading() {
    loading.style.display = 'block';
    analyzeBtn.disabled = true;
}

// Hide loading state
function hideLoading() {
    loading.style.display = 'none';
    analyzeBtn.disabled = false;
}

// Show error message
function showError(message) {
    errorMessage.textContent = message;
    error.style.display = 'block';
}

// Hide error message
function hideError() {
    error.style.display = 'none';
}

// Hide results
function hideResults() {
    results.style.display = 'none';
}

// Initialize the app
document.addEventListener('DOMContentLoaded', () => {
    if (!window.localStorage.getItem('localApiPort')) {
        window.localStorage.setItem('localApiPort', LOCAL_API_PORT);
    }
    console.log('Local FairFace group classifier initialized');
});
