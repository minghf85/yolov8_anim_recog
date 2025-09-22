// 全局变量
let currentApi = 'detect_recognize';
let detectionBoxes = [];
let tooltip = null;

// DOM加载完成后执行
document.addEventListener('DOMContentLoaded', function() {
    // 初始化工具提示
    createTooltip();
    
    // 初始化系统信息
    fetchSystemInfo();
    
    // 设置API标签点击事件
    document.querySelectorAll('.api-tab').forEach(tab => {
        tab.addEventListener('click', function() {
            document.querySelectorAll('.api-tab').forEach(t => t.classList.remove('active'));
            this.classList.add('active');
            currentApi = this.dataset.api;
        });
    });

    // 设置图片上传事件
    document.getElementById('imageUpload').addEventListener('change', function(e) {
        const file = e.target.files[0];
        if (file) {
            const reader = new FileReader();
            reader.onload = function(event) {
                const img = document.getElementById('imagePreview');
                img.src = event.target.result;
                img.style.display = 'block';
                
                // 清除之前的检测框
                clearDetectionBoxes();
            };
            reader.readAsDataURL(file);
        }
    });

    // 设置处理按钮点击事件
    document.getElementById('processBtn').addEventListener('click', processImage);
});

// 创建工具提示元素
function createTooltip() {
    tooltip = document.createElement('div');
    tooltip.className = 'tooltip-box';
    tooltip.style.display = 'none';
    document.body.appendChild(tooltip);
}

// 显示工具提示
function showTooltip(content, x, y) {
    tooltip.innerHTML = content;
    tooltip.style.display = 'block';
    
    // 计算提示框尺寸
    const tooltipWidth = tooltip.offsetWidth;
    const tooltipHeight = tooltip.offsetHeight;
    
    // 获取页面尺寸和滚动位置
    const scrollX = window.scrollX || window.pageXOffset;
    const scrollY = window.scrollY || window.pageYOffset;
    
    // 计算理想位置（鼠标右下方）
    let left = x + 15;
    let top = y + 15;
    
    // 检查是否会超出视口右侧
    if (left + tooltipWidth > document.documentElement.clientWidth + scrollX) {
        left = x - tooltipWidth - 5; // 显示在鼠标左侧
    }
    
    // 检查是否会超出视口底部
    if (top + tooltipHeight > document.documentElement.clientHeight + scrollY) {
        top = y - tooltipHeight - 5; // 显示在鼠标上方
    }
    
    // 应用最终位置（相对于文档而非视口）
    tooltip.style.position = 'absolute';
    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${top}px`;
}

// 隐藏工具提示
function hideTooltip() {
    tooltip.style.display = 'none';
}

// 获取系统信息
function fetchSystemInfo() {
    fetch('/health')
        .then(response => response.json())
        .then(data => {
            const systemInfo = document.getElementById('systemInfo');
            let html = `
                <p><strong>服务状态:</strong> <span class="badge bg-success">${data.status}</span></p>
                <p><strong>检测模型:</strong> ${data.detect_model_loaded ? '已加载' : '未加载'}</p>
                <p><strong>识别模型:</strong> ${data.recog_model_loaded ? '已加载' : '未加载'}</p>
                <p><strong>最后更新:</strong> ${new Date(data.timestamp * 1000).toLocaleString()}</p>
            `;
            systemInfo.innerHTML = html;
        });
}

// 处理图片
function processImage() {
    const fileInput = document.getElementById('imageUpload');
    const file = fileInput.files[0];
    
    if (!file) {
        alert('请先选择图片文件');
        return;
    }

    showLoading(true);
    clearDetectionBoxes();
    document.getElementById('characterList').innerHTML = '';
    document.getElementById('apiResponse').textContent = '处理中...';

    const formData = new FormData();
    formData.append('file', file);

    // 根据选择的API添加额外参数
    if (currentApi === 'detect_recognize') {
        formData.append('detect_conf', '0.1');
        formData.append('recog_conf', '0.1');
    }

    fetch(`/${currentApi}`, {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        showLoading(false);
        document.getElementById('apiResponse').textContent = JSON.stringify(data, null, 2);
        
        if (data.success) {
            // 显示识别结果
            displayResults(data);
        } else {
            alert('处理失败: ' + data.message);
        }
    })
    .catch(error => {
        showLoading(false);
        console.error('Error:', error);
        alert('处理过程中发生错误');
    });
}

// 显示加载状态
function showLoading(show) {
    document.querySelector('.loading-spinner').style.display = show ? 'block' : 'none';
    document.getElementById('processBtn').disabled = show;
}

// 显示结果
function displayResults(data) {
    const img = document.getElementById('imagePreview');
    const characterList = document.getElementById('characterList');
    
    // 确保图片仍然显示
    img.style.display = 'block';
    
    // 清空之前的结果
    characterList.innerHTML = '';
    
    // 显示检测框
    if (data.results && data.results.length > 0) {
        data.results.forEach(result => {
            if (result.detection) {
                const box = result.detection.box.xyxyn;
                createDetectionBox(img, box, result.detection.class_name, result.detection.confidence, result.recognition);
            }
            
            if (result.recognition) {
                const badge = document.createElement('span');
                badge.className = 'badge character-badge';
                badge.textContent = `${result.recognition.class_name} (${(result.recognition.confidence * 100).toFixed(1)}%)`;
                characterList.appendChild(badge);
            }
        });
    }
}

// 创建检测框
function createDetectionBox(img, box, label, confidence, recognition) {
    const container = document.querySelector('.result-container');
    const imgRect = img.getBoundingClientRect();
    
    const boxElement = document.createElement('div');
    boxElement.className = 'detection-box';
    
    // 计算检测框位置和尺寸
    const left = box[0] * imgRect.width;
    const top = box[1] * imgRect.height;
    const width = (box[2] - box[0]) * imgRect.width;
    const height = (box[3] - box[1]) * imgRect.height;
    
    boxElement.style.left = `${left}px`;
    boxElement.style.top = `${top}px`;
    boxElement.style.width = `${width}px`;
    boxElement.style.height = `${height}px`;
    
    // 设置鼠标悬停事件
    boxElement.addEventListener('mouseenter', function(e) {
        let tooltipContent = `
            <div><strong>检测结果:</strong> ${label} (${(confidence * 100).toFixed(1)}%)</div>
        `;
        
        if (recognition) {
            tooltipContent += `
                <div><strong>识别结果:</strong> ${recognition.class_name} (${(recognition.confidence * 100).toFixed(1)}%)</div>
            `;
        }
        
        showTooltip(tooltipContent, e.clientX, e.clientY);
    });
    
    boxElement.addEventListener('mouseleave', hideTooltip);
    boxElement.addEventListener('mousemove', function(e) {
        showTooltip(tooltip.innerHTML, e.pageX, e.pageY);
    });
    
    container.appendChild(boxElement);
    
    // 保存检测框引用以便后续清除
    detectionBoxes.push(boxElement);
}

// 清除检测框
function clearDetectionBoxes() {
    detectionBoxes.forEach(box => box.remove());
    detectionBoxes = [];
    hideTooltip();
}