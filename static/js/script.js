// ============================================
// GLOBAL VARIABLES
// ============================================

let currentAnalysis = null;
let radarChartInstance = null;

// ============================================
// DOM ELEMENTS
// ============================================

const kInput = document.getElementById('k-input');
const analyzeBtn = document.getElementById('analyze-btn');
const optimalBtn = document.getElementById('optimal-btn');
const loading = document.getElementById('loading');
const results = document.getElementById('results');
const optimalResults = document.getElementById('optimal-results');
const uploadBtn = document.getElementById('upload-btn');
const resetBtn = document.getElementById('reset-btn');
const fileInput = document.getElementById('file-input');
const datasetStatus = document.getElementById('dataset-status');

// ============================================
// INITIALIZATION
// ============================================

document.addEventListener('DOMContentLoaded', function () {
    console.log('Dashboard initialized');
    loadDataInfo();
    setupEventListeners();
});

// ============================================
// EVENT LISTENERS
// ============================================

function setupEventListeners() {
    analyzeBtn.addEventListener('click', performAnalysis);
    optimalBtn.addEventListener('click', findOptimalK);
    kInput.addEventListener('change', function (e) {
        const value = parseInt(e.target.value);
        if (value < 2) e.target.value = 2;
        if (value > 10) e.target.value = 10;
    });
    
    uploadBtn.addEventListener('click', uploadDataset);
    resetBtn.addEventListener('click', resetDataset);
    
    fileInput.addEventListener('change', function(e) {
        const filenameDisplay = document.getElementById('filename-display');
        if (e.target.files.length > 0) {
            filenameDisplay.textContent = `File: ${e.target.files[0].name}`;
            filenameDisplay.classList.remove('d-none');
        } else {
            filenameDisplay.classList.add('d-none');
        }
    });
}

// ============================================
// LOAD DATA INFO
// ============================================

function loadDataInfo() {
    fetch('/api/info')
        .then(response => response.json())
        .then(data => {
            document.getElementById('wilayah-count').textContent = data.total_rows.toLocaleString();
            document.getElementById('provinsi-count').textContent = data.total_kategori.toLocaleString();
            document.getElementById('fitur-count').textContent = data.fitur_clustering;
            
            if(data.is_custom) {
                datasetStatus.textContent = 'Uploaded Dataset';
                datasetStatus.className = 'badge badge-gold';
                resetBtn.classList.remove('d-none');
            } else {
                datasetStatus.textContent = 'Default Dataset';
                datasetStatus.className = 'badge badge-gold';
                resetBtn.classList.add('d-none');
            }
        })
        .catch(error => {
            console.error('Error:', error);
            showAlert('Gagal memuat info data', 'danger');
        });
}

// ============================================
// UPLOAD & RESET DATASET
// ============================================

function uploadDataset() {
    const file = fileInput.files[0];
    if (!file) {
        showAlert('Pilih file CSV!', 'warning');
        return;
    }
    
    const formData = new FormData();
    formData.append('file', file);
    showLoading(true);
    
    fetch('/api/upload', { method: 'POST', body: formData })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            showAlert(data.message, 'success');
            loadDataInfo();
            hideResults();
        } else {
            throw new Error(data.error);
        }
    })
    .catch(error => showAlert(error.message, 'danger'))
    .finally(() => showLoading(false));
}

function resetDataset() {
    showLoading(true);
    fetch('/api/reset', { method: 'POST' })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                showAlert(data.message, 'info');
                loadDataInfo();
                hideResults();
                fileInput.value = '';
                document.getElementById('filename-display').classList.add('d-none');
            }
        })
        .finally(() => showLoading(false));
}

// ============================================
// PERFORM ANALYSIS
// ============================================

function performAnalysis() {
    const k = parseInt(kInput.value);
    if (!k || k < 2 || k > 10) {
        showAlert('K harus 2-10!', 'warning');
        return;
    }

    showLoading(true);
    hideResults();
    hideOptimalResults();

    fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ k: k })
    })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            displayResults(data);
            showAlert(`Analisis K=${k} Selesai`, 'success');
            currentAnalysis = data;
        } else {
            throw new Error(data.error);
        }
    })
    .catch(error => showAlert(error.message, 'danger'))
    .finally(() => showLoading(false));
}

// ============================================
// DISPLAY RESULTS
// ============================================

function displayResults(data) {
    document.getElementById('k-value').textContent = data.k;
    document.getElementById('sil-score').textContent = (data.silhouette_score).toFixed(4);
    document.getElementById('clustering-plot').src = data.clustering_plot;
    document.getElementById('distribution-plot').src = data.distribution_plot;

    renderRadarChart(data.radar_data);
    displayCharacteristics(data.characteristics);
    displayTable(data.hasil_detail, data.headers);

    results.classList.remove('d-none');
    setTimeout(() => results.scrollIntoView({ behavior: 'smooth' }), 100);
}

// ============================================
// RADAR CHART RENDERING
// ============================================

function renderRadarChart(radarData) {
    const ctx = document.getElementById('radar-chart').getContext('2d');
    
    if (radarChartInstance) {
        radarChartInstance.destroy();
    }

    const datasets = radarData.datasets.map((ds, index) => {
        const color = getClusterColor(index);
        return {
            label: ds.label,
            data: ds.data,
            fill: true,
            backgroundColor: color + '33', // 20% opacity
            borderColor: color,
            pointBackgroundColor: color,
            pointBorderColor: '#fff',
            pointHoverBackgroundColor: '#fff',
            pointHoverBorderColor: color
        };
    });

    radarChartInstance = new Chart(ctx, {
        type: 'radar',
        data: {
            labels: radarData.labels,
            datasets: datasets
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                r: {
                    angleLines: { color: 'rgba(255,255,255,0.1)' },
                    grid: { color: 'rgba(255,255,255,0.1)' },
                    pointLabels: {
                        color: '#94a3b8',
                        font: { size: 10, family: "'Outfit', sans-serif" }
                    },
                    ticks: { display: false, stepSize: 0.2 },
                    suggestedMin: 0,
                    suggestedMax: 1
                }
            },
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: '#1e293b',
                    titleFont: { family: "'Outfit', sans-serif" },
                    bodyFont: { family: "'Outfit', sans-serif" },
                    padding: 12,
                    cornerRadius: 8
                }
            }
        }
    });
}

// ============================================
// DISPLAY CHARACTERISTICS
// ============================================

function displayCharacteristics(characteristics) {
    const container = document.getElementById('characteristics-container');
    let allHtml = '';

    Object.entries(characteristics).forEach(([clusterName, data]) => {
        const clusterId = parseInt(clusterName.split(' ')[1]);
        const clusterColor = getClusterColor(clusterId);
        
        let statsHtml = '';
        Object.entries(data).forEach(([key, val]) => {
            if(key !== 'Sample') {
                statsHtml += `
                <div class="stat">
                    <span class="stat-label">${key}:</span>
                    <span class="stat-value">${val}</span>
                </div>`;
            }
        });

        allHtml += `
            <div class="characteristic-item" style="border-left-color: ${clusterColor}">
                <h6 style="color: ${clusterColor}; font-weight: 800; margin-bottom: 15px; font-size: 1.1rem;">
                    <i class="fas fa-layer-group"></i> ${clusterName}
                </h6>
                ${statsHtml}
                <div style="margin-top: 15px; padding-top: 15px; border-top: 1px solid var(--border-color);">
                    <small style="color: var(--text-muted); display: block; margin-bottom: 5px;"><strong>Sample:</strong></small>
                    <div style="font-size: 0.8rem; color: var(--text-primary); line-height: 1.4;">
                        ${data['Sample'].join(', ')}
                    </div>
                </div>
            </div>
        `;
    });
    
    container.innerHTML = allHtml;
}

// ============================================
// DISPLAY TABLE
// ============================================

function displayTable(data, headers) {
    if(headers && headers.length >= 3) {
        document.getElementById('th-col1').textContent = headers[0];
        document.getElementById('th-col2').textContent = headers[1];
        document.getElementById('th-col3').textContent = headers[2];
    }

    const tbody = document.getElementById('table-body');
    let allHtml = '';
    const maxRows = Math.min(data.length, 500);

    for (let i = 0; i < maxRows; i++) {
        const row = data[i];
        const color = getClusterColor(row.Cluster);
        allHtml += `
            <tr>
                <td>${row.Col1}</td>
                <td>${row.Col2}</td>
                <td>
                    <span class="badge" style="background: ${color}22; color: ${color}; border: 1px solid ${color}44;">
                        Cluster ${row.Cluster}
                    </span>
                </td>
            </tr>
        `;
    }
    
    if (data.length > 500) {
        allHtml += `<tr><td colspan="3" style="text-align: center; color: var(--text-muted); padding: 20px;">Menampilkan 500 dari ${data.length} data</td></tr>`;
    }

    tbody.innerHTML = allHtml;
}

// ============================================
// OPTIMAL K
// ============================================

function findOptimalK() {
    showLoading(true);
    hideResults();
    hideOptimalResults();

    fetch('/api/optimal-k')
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            displayOptimalResults(data);
            showAlert(`Rekomendasi K: ${data.optimal_k}`, 'success');
        } else {
            throw new Error(data.error);
        }
    })
    .catch(error => showAlert(error.message, 'danger'))
    .finally(() => showLoading(false));
}

function displayOptimalResults(data) {
    document.getElementById('optimal-k-value').textContent = data.optimal_k;
    document.getElementById('elbow-plot').src = data.elbow_plot;
    document.getElementById('silhouette-plot').src = data.silhouette_plot;
    kInput.value = data.optimal_k;
    optimalResults.classList.remove('d-none');
    setTimeout(() => optimalResults.scrollIntoView({ behavior: 'smooth' }), 100);
}

// ============================================
// UTILITIES
// ============================================

function showLoading(show) {
    loading.classList.toggle('d-none', !show);
}

function hideResults() { results.classList.add('d-none'); }
function hideOptimalResults() { optimalResults.classList.add('d-none'); }

function showAlert(message, type = 'info') {
    const alertId = 'alert-' + Date.now();
    const alertHTML = `
        <div id="${alertId}" class="alert alert-${type}">
            <i class="fas fa-${getAlertIcon(type)}"></i> ${message}
        </div>
    `;
    const sidebar = document.querySelector('.sidebar');
    sidebar.insertAdjacentHTML('afterbegin', alertHTML);
    setTimeout(() => {
        const el = document.getElementById(alertId);
        if (el) el.remove();
    }, 5000);
}

function getAlertIcon(type) {
    return { success: 'check-circle', danger: 'exclamation-circle', warning: 'exclamation-triangle', info: 'info-circle' }[type] || 'info-circle';
}

function getClusterColor(id) {
    const palette = ['#c5a059', '#6366f1', '#10b981', '#f43f5e', '#8b5cf6', '#06b6d4', '#f59e0b', '#ec4899', '#3b82f6', '#14b8a6'];
    return palette[id % palette.length];
}