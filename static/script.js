// Global Variables
let currentImage = null;
let currentFunction = 'detect_recognize';
let analysisResults = null;

// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const uploadPreview = document.getElementById('uploadPreview');
const previewImage = document.getElementById('previewImage');
const fileName = document.getElementById('fileName');
const fileSize = document.getElementById('fileSize');
const analyzeBtn = document.getElementById('analyzeBtn');
const clearBtn = document.getElementById('clearBtn');
const resultsSection = document.getElementById('resultsSection');
const loadingOverlay = document.getElementById('loadingOverlay');
const loadingStatus = document.getElementById('loadingStatus');

// Initialize Application
document.addEventListener('DOMContentLoaded', function() {
    initializeEventListeners();
    checkServerStatus();
    initializeSliders();
    updateParameterVisibility(); // Initialize parameter visibility based on default function
});

// Event Listeners
function initializeEventListeners() {
    // File Upload Events
    const uploadBtn = document.getElementById('uploadBtn');
    uploadBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        fileInput.click();
    });
    
    uploadArea.addEventListener('dragover', handleDragOver);
    uploadArea.addEventListener('dragleave', handleDragLeave);
    uploadArea.addEventListener('drop', handleDrop);
    fileInput.addEventListener('change', handleFileSelect);
    
    // Function Selection Events
    document.querySelectorAll('.function-btn').forEach(btn => {
        btn.addEventListener('click', handleFunctionSelect);
    });
    
    // Action Buttons
    analyzeBtn.addEventListener('click', analyzeImage);
    clearBtn.addEventListener('click', clearResults);
}

// Drag and Drop Handlers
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

// File Selection Handler
function handleFileSelect(e) {
    const file = e.target.files[0];
    if (file) {
        handleFile(file);
    }
    // Clear the input value to allow selecting the same file again
    e.target.value = '';
}

// File Processing
function handleFile(file) {
    // Validate file type
    if (!file.type.startsWith('image/')) {
        showError('请选择有效的图片文件 (JPG, PNG, WEBP)');
        return;
    }
    
    // Validate file size (max 10MB)
    if (file.size > 10 * 1024 * 1024) {
        showError('文件大小不能超过 10MB');
        return;
    }
    
    currentImage = file;
    
    // Display preview
    const reader = new FileReader();
    reader.onload = function(e) {
        previewImage.src = e.target.result;
        fileName.textContent = file.name;
        fileSize.textContent = formatFileSize(file.size);
        uploadPreview.style.display = 'flex';
        analyzeBtn.disabled = false;
    };
    reader.readAsDataURL(file);
}

// Function Selection Handler
function handleFunctionSelect(e) {
    // Remove active class from all buttons
    document.querySelectorAll('.function-btn').forEach(btn => {
        btn.classList.remove('active');
    });
    
    // Add active class to clicked button
    e.currentTarget.classList.add('active');
    
    // Update current function
    currentFunction = e.currentTarget.dataset.function;
    
    // Update parameter visibility based on function
    updateParameterVisibility();
}

// Parameter Visibility
function updateParameterVisibility() {
    const detectConfGroup = document.querySelector('label[for="detectConf"]').parentElement;
    const recogConfGroup = document.querySelector('label[for="recogConf"]').parentElement;
    const iouGroup = document.querySelector('label[for="iouThreshold"]').parentElement;
    const maxDetGroup = document.querySelector('label[for="maxDet"]').parentElement;
    
    // Show/hide parameters based on function
    switch(currentFunction) {
        case 'detect':
            detectConfGroup.style.display = 'flex';
            recogConfGroup.style.display = 'none';
            iouGroup.style.display = 'flex';
            maxDetGroup.style.display = 'flex';
            break;
        case 'recognize':
            detectConfGroup.style.display = 'none';
            recogConfGroup.style.display = 'flex';
            iouGroup.style.display = 'none';
            maxDetGroup.style.display = 'none';
            break;
        case 'detect_recognize':
            detectConfGroup.style.display = 'flex';
            recogConfGroup.style.display = 'flex';
            iouGroup.style.display = 'flex';
            maxDetGroup.style.display = 'flex';
            break;
    }
}

// Initialize Sliders
function initializeSliders() {
    const sliders = document.querySelectorAll('input[type="range"]');
    sliders.forEach(slider => {
        const valueDisplay = slider.parentElement.querySelector('.slider-value');
        
        // Set initial value with appropriate formatting
        updateSliderValue(slider, valueDisplay);
        
        // Update value on change
        slider.addEventListener('input', function() {
            updateSliderValue(this, valueDisplay);
        });
    });
}

// Update slider value display with appropriate formatting
function updateSliderValue(slider, valueDisplay) {
    const value = parseFloat(slider.value);
    
    // Format based on slider type
    if (slider.id === 'maxDet') {
        // Integer value for max detection count
        valueDisplay.textContent = Math.round(value).toString();
    } else {
        // Decimal value for confidence and IoU thresholds
        valueDisplay.textContent = value.toFixed(2);
    }
}

// Server Status Check
async function checkServerStatus() {
    try {
        const response = await fetch('/health');
        const data = await response.json();
        
        updateStatusIndicator('server-status', data.status === 'healthy');
        updateStatusIndicator('model-status', data.detect_model_loaded && data.recog_model_loaded);
        
    } catch (error) {
        updateStatusIndicator('server-status', false);
        updateStatusIndicator('model-status', false);
        console.error('Failed to check server status:', error);
    }
}

// Update Status Indicator
function updateStatusIndicator(elementId, isOnline) {
    const statusItem = document.getElementById(elementId);
    const indicator = statusItem.querySelector('.status-indicator');
    
    if (isOnline) {
        indicator.classList.add('online');
        indicator.classList.remove('offline');
    } else {
        indicator.classList.add('offline');
        indicator.classList.remove('online');
    }
}

// Validate Parameters
function validateParameters() {
    const detectConf = parseFloat(document.getElementById('detectConf').value);
    const recogConf = parseFloat(document.getElementById('recogConf').value);
    const iouThreshold = parseFloat(document.getElementById('iouThreshold').value);
    const maxDet = parseInt(document.getElementById('maxDet').value);
    
    // Validate ranges
    if (detectConf < 0.01 || detectConf > 0.99) {
        showError('检测置信度必须在 0.01 和 0.99 之间');
        return false;
    }
    
    if (recogConf < 0.01 || recogConf > 0.99) {
        showError('识别置信度必须在 0.01 和 0.99 之间');
        return false;
    }
    
    if (iouThreshold < 0.1 || iouThreshold > 0.9) {
        showError('IoU 阈值必须在 0.1 和 0.9 之间');
        return false;
    }
    
    if (maxDet < 1 || maxDet > 200) {
        showError('最大检测数必须在 1 和 200 之间');
        return false;
    }
    
    return true;
}

// Analyze Image
async function analyzeImage() {
    if (!currentImage) {
        showError('请先选择图片');
        return;
    }
    
    // Validate parameters before sending
    if (!validateParameters()) {
        return;
    }
    
    showLoading('正在分析图像...');
    
    try {
        const formData = new FormData();
        formData.append('file', currentImage);
        
        // Add parameters based on function
        if (currentFunction === 'detect' || currentFunction === 'detect_recognize') {
            const detectConf = document.getElementById('detectConf').value;
            const iouThreshold = document.getElementById('iouThreshold').value;
            const maxDet = document.getElementById('maxDet').value;
            
            formData.append('detect_conf', detectConf);
            formData.append('iou_threshold', iouThreshold);
            formData.append('max_det', parseInt(maxDet));
            
            console.log(`检测参数: detect_conf=${detectConf}, iou_threshold=${iouThreshold}, max_det=${maxDet}`);
        }
        
        if (currentFunction === 'recognize' || currentFunction === 'detect_recognize') {
            const recogConf = document.getElementById('recogConf').value;
            formData.append('recog_conf', recogConf);
            
            console.log(`识别参数: recog_conf=${recogConf}`);
        }
        
        updateLoadingStatus('发送请求到服务器...');
        
        const response = await fetch(`/${currentFunction}`, {
            method: 'POST',
            body: formData
        });
        
        updateLoadingStatus('处理服务器响应...');
        
        if (!response.ok) {
            throw new Error(`HTTP ${response.status}: ${response.statusText}`);
        }
        
        const data = await response.json();
        
        if (data.success) {
            analysisResults = data;
            displayResults(data);
            showSuccess(data.message);
        } else {
            throw new Error(data.message || '分析失败');
        }
        
    } catch (error) {
        console.error('Analysis failed:', error);
        showError(`分析失败: ${error.message}`);
    } finally {
        hideLoading();
    }
}

// Display Results
function displayResults(data) {
    resultsSection.style.display = 'block';
    
    // Update summary cards
    const detectionCount = data.results ? data.results.length : 0;
    const recognitionCount = data.results ? data.results.filter(r => r.recognition).length : 0;
    
    document.getElementById('detectionCount').textContent = detectionCount;
    document.getElementById('recognitionCount').textContent = recognitionCount;
    document.getElementById('processingTime').textContent = `${(data.processing_time * 1000).toFixed(1)}ms`;
    
    // Display original image with detection boxes
    displayImageWithDetections(data);
    
    // Display detection details
    displayDetectionDetails(data.results);
    
    // Display performance stats
    displayPerformanceStats(data);
    
    // Scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth' });
}

// Display Image with Detections
function displayImageWithDetections(data) {
    const originalImage = document.getElementById('originalImage');
    const canvas = document.getElementById('detectionCanvas');
    const ctx = canvas.getContext('2d');
    
    originalImage.src = previewImage.src;
    
    originalImage.onload = function() {
        // Get the actual displayed size of the image (after CSS scaling)
        const displayedWidth = originalImage.clientWidth;
        const displayedHeight = originalImage.clientHeight;
        
        // Set canvas size to match the displayed image size
        canvas.width = displayedWidth;
        canvas.height = displayedHeight;
        
        // Position canvas exactly over the image
        canvas.style.width = displayedWidth + 'px';
        canvas.style.height = displayedHeight + 'px';
        
        // Clear canvas
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        
        // Store detection data for click handling
        window.detectionData = data.results || [];
        
        // Calculate scale factors
        const scaleX = displayedWidth / originalImage.naturalWidth;
        const scaleY = displayedHeight / originalImage.naturalHeight;
        
        // Draw detection boxes
        if (data.results && data.results.length > 0) {
            data.results.forEach((result, index) => {
                if (result.detection && result.detection.box) {
                    drawDetectionBox(ctx, result.detection, index, scaleX, scaleY);
                }
            });
        }
        
        // Add hover event listener to canvas
        addCanvasHoverListener(canvas, scaleX, scaleY);
    };
}

// Draw Detection Box
function drawDetectionBox(ctx, detection, index, scaleX, scaleY) {
    const box = detection.box.xyxy; // [x1, y1, x2, y2]
    const [x1, y1, x2, y2] = box;
    
    // Scale coordinates to match displayed image size
    const scaledX1 = x1 * scaleX;
    const scaledY1 = y1 * scaleY;
    const scaledX2 = x2 * scaleX;
    const scaledY2 = y2 * scaleY;
    
    // Generate color based on index
    const colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8', '#F7DC6F'];
    const color = colors[index % colors.length];
    
    // Draw bounding box with thicker line and semi-transparent fill
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.strokeRect(scaledX1, scaledY1, scaledX2 - scaledX1, scaledY2 - scaledY1);
    
    // Add semi-transparent fill for better visibility
    ctx.fillStyle = color + '20'; // 20 = ~12% opacity
    ctx.fillRect(scaledX1, scaledY1, scaledX2 - scaledX1, scaledY2 - scaledY1);
    
    // Store box info for click detection (using scaled coordinates)
    detection._scaledBox = {
        x1: scaledX1,
        y1: scaledY1,
        x2: scaledX2,
        y2: scaledY2,
        index: index
    };
}

// Add Canvas Hover Listener
function addCanvasHoverListener(canvas, scaleX, scaleY) {
    // Remove existing listeners
    canvas.removeEventListener('mousemove', canvas._mouseMoveHandler);
    canvas.removeEventListener('mouseleave', canvas._mouseLeaveHandler);
    
    let currentHoveredBox = -1;
    
    // Create mouse move handler
    canvas._mouseMoveHandler = function(event) {
        const rect = canvas.getBoundingClientRect();
        const mouseX = event.clientX - rect.left;
        const mouseY = event.clientY - rect.top;
        
        let foundBox = -1;
        
        // Check which detection box is being hovered
        if (window.detectionData) {
            for (let i = 0; i < window.detectionData.length; i++) {
                const result = window.detectionData[i];
                const detection = result.detection;
                
                if (detection._scaledBox) {
                    const box = detection._scaledBox;
                    if (mouseX >= box.x1 && mouseX <= box.x2 && 
                        mouseY >= box.y1 && mouseY <= box.y2) {
                        foundBox = i;
                        break;
                    }
                }
            }
        }
        
        // Show/hide tooltip based on hover state
        if (foundBox !== -1 && foundBox !== currentHoveredBox) {
            currentHoveredBox = foundBox;
            showHoverTooltip(window.detectionData[foundBox], foundBox, event.clientX, event.clientY);
        } else if (foundBox === -1 && currentHoveredBox !== -1) {
            currentHoveredBox = -1;
            hideHoverTooltip();
        } else if (foundBox !== -1) {
            // Update tooltip position if still hovering the same box
            updateTooltipPosition(event.clientX, event.clientY);
        }
    };
    
    // Create mouse leave handler
    canvas._mouseLeaveHandler = function(event) {
        currentHoveredBox = -1;
        hideHoverTooltip();
    };
    
    // Add event listeners
    canvas.addEventListener('mousemove', canvas._mouseMoveHandler);
    canvas.addEventListener('mouseleave', canvas._mouseLeaveHandler);
}

// Show Hover Tooltip
function showHoverTooltip(result, index, mouseX, mouseY) {
    const tooltip = document.getElementById('hoverTooltip');
    const tooltipContent = document.getElementById('tooltipContent');
    
    const detection = result.detection;
    const recognition = result.recognition;
    
    let content = `
        <div class="tooltip-section">
            <div class="tooltip-title">检测信息</div>
            <div class="tooltip-info">
                <span class="tooltip-label">类别:</span>
                <span class="tooltip-value">${detection.class_name}</span>
            </div>
            <div class="tooltip-info">
                <span class="tooltip-label">置信度:</span>
                <span class="tooltip-value">${(detection.confidence * 100).toFixed(1)}%</span>
            </div>
        </div>
    `;
    
    if (recognition) {
        content += `
            <div class="tooltip-section">
                <div class="tooltip-title">识别信息</div>
                <div class="tooltip-info">
                    <span class="tooltip-label">角色:</span>
                    <span class="tooltip-value">${recognition.class_name}</span>
                </div>
                <div class="tooltip-info">
                    <span class="tooltip-label">识别置信度:</span>
                    <span class="tooltip-value">${(recognition.confidence * 100).toFixed(1)}%</span>
                </div>
            </div>
        `;
    } else {
        content += `
            <div class="tooltip-section">
                <div class="tooltip-title">识别信息</div>
                <div class="tooltip-info">
                    <span class="tooltip-value" style="color: #ffa500;">未能识别具体角色</span>
                </div>
            </div>
        `;
    }
    
    tooltipContent.innerHTML = content;
    updateTooltipPosition(mouseX, mouseY);
    tooltip.style.display = 'block';
}

// Hide Hover Tooltip
function hideHoverTooltip() {
    const tooltip = document.getElementById('hoverTooltip');
    tooltip.style.display = 'none';
}

// Update Tooltip Position
function updateTooltipPosition(mouseX, mouseY) {
    const tooltip = document.getElementById('hoverTooltip');
    const tooltipRect = tooltip.getBoundingClientRect();
    const windowWidth = window.innerWidth;
    const windowHeight = window.innerHeight;
    
    // Calculate position with offset to avoid cursor overlap
    let left = mouseX + 15;
    let top = mouseY - 10;
    
    // Adjust if tooltip would go off screen
    if (left + tooltipRect.width > windowWidth) {
        left = mouseX - tooltipRect.width - 15;
    }
    
    if (top + tooltipRect.height > windowHeight) {
        top = mouseY - tooltipRect.height - 10;
    }
    
    // Ensure tooltip doesn't go off the left or top edge
    left = Math.max(10, left);
    top = Math.max(10, top);
    
    tooltip.style.left = left + 'px';
    tooltip.style.top = top + 'px';
}

// Show Detection Modal
function showDetectionModal(result, index) {
    const modal = document.getElementById('detectionModal');
    const modalTitle = document.getElementById('modalTitle');
    const modalBody = document.getElementById('modalBody');
    
    const detection = result.detection;
    const recognition = result.recognition;
    
    modalTitle.textContent = `检测目标 #${index + 1}`;
    
    const coords = detection.box.xyxy;
    const coordsText = `位置: (${coords[0].toFixed(0)}, ${coords[1].toFixed(0)}) - (${coords[2].toFixed(0)}, ${coords[3].toFixed(0)})`;
    
    let content = `
        <div class="modal-info-section">
            <h4><i class="fas fa-crosshairs"></i> 检测信息</h4>
            <div class="info-grid">
                <div class="info-item">
                    <span class="info-label">类别:</span>
                    <span class="info-value">${detection.class_name}</span>
                </div>
                <div class="info-item">
                    <span class="info-label">置信度:</span>
                    <span class="info-value">${(detection.confidence * 100).toFixed(1)}%</span>
                </div>
                <div class="info-item">
                    <span class="info-label">坐标:</span>
                    <span class="info-value">${coordsText}</span>
                </div>
                <div class="info-item">
                    <span class="info-label">尺寸:</span>
                    <span class="info-value">${(coords[2] - coords[0]).toFixed(0)} × ${(coords[3] - coords[1]).toFixed(0)} px</span>
                </div>
            </div>
        </div>
    `;
    
    if (recognition) {
        content += `
            <div class="modal-info-section">
                <h4><i class="fas fa-user-tag"></i> 识别信息</h4>
                <div class="info-grid">
                    <div class="info-item">
                        <span class="info-label">角色:</span>
                        <span class="info-value">${recognition.class_name}</span>
                    </div>
                    <div class="info-item">
                        <span class="info-label">识别置信度:</span>
                        <span class="info-value">${(recognition.confidence * 100).toFixed(1)}%</span>
                    </div>
                </div>
            </div>
        `;
    } else {
        content += `
            <div class="modal-info-section">
                <h4><i class="fas fa-exclamation-triangle"></i> 识别信息</h4>
                <p class="no-recognition">未能识别具体角色</p>
            </div>
        `;
    }
    
    modalBody.innerHTML = content;
    modal.style.display = 'flex';
    
    // Add click outside to close functionality
    modal.onclick = function(event) {
        if (event.target === modal) {
            hideDetectionModal();
        }
    };
}

// Hide Detection Modal
function hideDetectionModal() {
    const modal = document.getElementById('detectionModal');
    modal.style.display = 'none';
}

// Make function globally accessible
window.hideDetectionModal = hideDetectionModal;

// Display Detection Details
function displayDetectionDetails(results) {
    const container = document.getElementById('detectionList');
    container.innerHTML = '';
    
    if (!results || results.length === 0) {
        container.innerHTML = '<div class="no-results">未检测到任何目标</div>';
        return;
    }
    
    results.forEach((result, index) => {
        const item = document.createElement('div');
        item.className = 'detection-item';
        
        const detection = result.detection;
        const recognition = result.recognition;
        
        const coords = detection.box.xyxy;
        const coordsText = `位置: (${coords[0].toFixed(0)}, ${coords[1].toFixed(0)}) - (${coords[2].toFixed(0)}, ${coords[3].toFixed(0)})`;
        
        let content = `
            <div class="detection-item-header">
                <h5>检测目标 #${index + 1}</h5>
                <span class="confidence-badge">${(detection.confidence * 100).toFixed(1)}%</span>
            </div>
            <div class="detection-coords">${coordsText}</div>
        `;
        
        if (recognition) {
            content += `
                <div style="margin-top: 0.5rem; padding: 0.5rem; background: #e6fffa; border-radius: 5px;">
                    <strong>识别结果:</strong> ${recognition.class_name} 
                    <span style="color: #059669;">(${(recognition.confidence * 100).toFixed(1)}%)</span>
                </div>
            `;
        }
        
        item.innerHTML = content;
        container.appendChild(item);
    });
}

// Display Performance Stats
function displayPerformanceStats(data) {
    const container = document.getElementById('performanceStats');
    container.innerHTML = '';
    
    const stats = [
        ['处理时间', `${(data.processing_time * 1000).toFixed(1)} ms`],
        ['检测数量', data.results ? data.results.length : 0],
        ['成功识别', data.results ? data.results.filter(r => r.recognition).length : 0]
    ];
    
    if (data.inference_stats) {
        const inferenceStats = data.inference_stats;
        
        if (inferenceStats.preprocess_time) {
            stats.push(['预处理时间', `${inferenceStats.preprocess_time.toFixed(1)} ms`]);
        }
        if (inferenceStats.inference_time) {
            stats.push(['推理时间', `${inferenceStats.inference_time.toFixed(1)} ms`]);
        }
        if (inferenceStats.postprocess_time) {
            stats.push(['后处理时间', `${inferenceStats.postprocess_time.toFixed(1)} ms`]);
        }
        if (inferenceStats.image_shape) {
            stats.push(['图像尺寸', `${inferenceStats.image_shape[1]}×${inferenceStats.image_shape[0]}`]);
        }
    }
    
    stats.forEach(([label, value]) => {
        const item = document.createElement('div');
        item.className = 'stat-item';
        item.innerHTML = `
            <span class="stat-label">${label}</span>
            <span class="stat-value">${value}</span>
        `;
        container.appendChild(item);
    });
}

// Clear Results
function clearResults() {
    resultsSection.style.display = 'none';
    uploadPreview.style.display = 'none';
    currentImage = null;
    analysisResults = null;
    window.detectionData = null;
    analyzeBtn.disabled = true;
    fileInput.value = '';
    
    // Hide tooltip
    hideHoverTooltip();
    
    // Clear canvas
    const canvas = document.getElementById('detectionCanvas');
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
}

// Loading Functions
function showLoading(message) {
    loadingStatus.textContent = message;
    loadingOverlay.style.display = 'flex';
}

function updateLoadingStatus(message) {
    loadingStatus.textContent = message;
}

function hideLoading() {
    loadingOverlay.style.display = 'none';
}

// Toast Functions
function showError(message) {
    const errorToast = document.getElementById('errorToast');
    const errorMessage = document.getElementById('errorMessage');
    
    errorMessage.textContent = message;
    errorToast.style.display = 'flex';
    
    // Auto hide after 5 seconds
    setTimeout(hideError, 5000);
}

function showSuccess(message) {
    const successToast = document.getElementById('successToast');
    const successMessage = document.getElementById('successMessage');
    
    successMessage.textContent = message;
    successToast.style.display = 'flex';
    
    // Auto hide after 3 seconds
    setTimeout(hideSuccess, 3000);
}

function hideError() {
    document.getElementById('errorToast').style.display = 'none';
}

function hideSuccess() {
    document.getElementById('successToast').style.display = 'none';
}

// Utility Functions
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

// Periodic status check
setInterval(checkServerStatus, 30000); // Check every 30 seconds
