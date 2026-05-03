document.addEventListener('DOMContentLoaded', () => {
    let charts = {};

    // Initial load
    fetchStats();
    fetchComparison();
    fetchHistory();

    // Tab Switching
    window.showTab = (tabId) => {
        document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        document.getElementById(`${tabId}-tab`).classList.add('active');
        event.currentTarget.classList.add('active');
        
        // Refresh charts on tab show
        if(tabId === 'history') fetchHistory();
        if(tabId === 'comparison') fetchComparison();
    };

    // Prediction
    document.getElementById('btn-predict').addEventListener('click', async () => {
        const temp = document.getElementById('input-temp').value;
        const hour = document.getElementById('input-hour').value;

        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ temperature: parseFloat(temp), hour: parseInt(hour) })
        });

        const data = await response.json();
        displayPrediction(data);
    });

    function displayPrediction(data) {
        const out = document.getElementById('prediction-card');
        out.style.display = 'block';
        document.getElementById('pred-val').innerText = `${data.prediction} kWh`;
        document.getElementById('pred-conf').innerText = `${data.confidence}%`;
        
        const badge = document.getElementById('usage-badge');
        badge.innerText = data.usage_level.toUpperCase();
        badge.className = `badge badge-${data.usage_level.toLowerCase()}`;

        // Recommendations
        const recList = document.getElementById('recommendations-list');
        recList.innerHTML = data.recommendations.map(r => `<div class="rec-item">${r}</div>`).join('');

        // Explainability
        document.getElementById('plain-explanation').innerText = 
            `Based on current factors (${data.prediction} kWh predicted), the load is classified as ${data.usage_level}. 
             The AI is ${data.confidence}% confident in this result using ${data.model} model.`;

        // Feature Impact Cards
        const cardList = document.getElementById('local-explain-cards');
        cardList.innerHTML = data.explainability.map(e => `
            <div class="card" style="padding: 1rem; border-top: 2px solid ${e.impact === 'increases load' ? '#ff3b30' : '#00ff88'}">
                <div class="stat-label">${e.feature}</div>
                <div style="font-size: 1.1rem; font-weight: 700;">${e.value}</div>
                <div style="font-size: 0.7rem; color: ${e.impact === 'increases load' ? '#ff3b30' : '#00ff88'}">${e.impact.toUpperCase()}</div>
            </div>
        `).join('');

        // SHAP Style Chart
        initShapChart(data.explainability);
    }

    async function fetchStats() {
        const res = await fetch('/api/stats');
        const data = await res.json();
        document.getElementById('avg-daily').innerText = data.summary.avg_daily;
        initUsageChart(data.daily_usage);
    }

    async function fetchComparison() {
        const res = await fetch('/api/comparison');
        const data = await res.json();
        
        // Comparison Cards
        const cardList = document.getElementById('comparison-cards');
        cardList.innerHTML = data.map(m => `
            <div class="card comp-card">
                <h4>${m.model}</h4>
                <div class="main-val">${m.accuracy}%</div>
                <div class="sub-metrics">
                    <span>F1: ${m.f1}%</span>
                    <span>P: ${m.precision}%</span>
                </div>
            </div>
        `).join('');

        // Table
        const tbody = document.querySelector('#comparison-table tbody');
        tbody.innerHTML = data.map(m => `
            <tr>
                <td>${m.model.toUpperCase()}</td>
                <td>${m.accuracy}%</td>
                <td>${m.precision}%</td>
                <td>${m.recall}%</td>
                <td>${m.f1}%</td>
                <td>${m.accuracy > 95 ? '<span class="badge" style="background: var(--secondary-color)">BEST</span>' : '-'}</td>
            </tr>
        `).join('');

        initRadarChart(data);
        initComparisonBarChart(data);
    }

    async function fetchHistory() {
        const res = await fetch('/api/history');
        const data = await res.json();
        if(!data.length) return;

        // Table
        const tbody = document.querySelector('#history-table tbody');
        tbody.innerHTML = data.map(h => `
            <tr>
                <td>${h.time}</td>
                <td><span class="badge badge-${h.usage_level.toLowerCase()}">${h.usage_level}</span></td>
                <td>${h.confidence}%</td>
                <td>${h.model}</td>
            </tr>
        `).join('');

        initHistoryCharts(data);
    }

    // Chart Initializations
    function initUsageChart(daily) {
        const ctx = document.getElementById('usageChart').getContext('2d');
        if(charts.usage) charts.usage.destroy();
        charts.usage = new Chart(ctx, {
            type: 'line',
            data: { labels: Object.keys(daily), datasets: [{ data: Object.values(daily), borderColor: '#00f2ff', tension: 0.4, fill: true, backgroundColor: 'rgba(0, 242, 255, 0.05)' }] },
            options: chartOptions()
        });
    }

    function initRadarChart(data) {
        const ctx = document.getElementById('radarChartComparison').getContext('2d');
        if(charts.radar) charts.radar.destroy();
        charts.radar = new Chart(ctx, {
            type: 'radar',
            data: {
                labels: ['Accuracy', 'Precision', 'Recall', 'F1'],
                datasets: data.map((m, i) => ({
                    label: m.model,
                    data: [m.accuracy, m.precision, m.recall, m.f1],
                    borderColor: ['#00f2ff', '#7000ff', '#00ff88', '#ff3b30', '#ff9500'][i % 5],
                    backgroundColor: 'transparent'
                }))
            },
            options: { ...chartOptions(), scales: { r: { grid: { color: 'rgba(0,0,0,0.1)' }, ticks: { display: false } } } }
        });
    }

    function initComparisonBarChart(data) {
        const ctx = document.getElementById('barChartComparison').getContext('2d');
        if(charts.barComp) charts.barComp.destroy();
        charts.barComp = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: data.map(m => m.model),
                datasets: [
                    { label: 'Accuracy', data: data.map(m => m.accuracy), backgroundColor: '#0ea5e9' },
                    { label: 'Precision', data: data.map(m => m.precision), backgroundColor: '#8b5cf6' },
                    { label: 'Recall', data: data.map(m => m.recall), backgroundColor: '#10b981' },
                    { label: 'F1', data: data.map(m => m.f1), backgroundColor: '#f59e0b' }
                ]
            },
            options: {
                ...chartOptions(),
                plugins: { legend: { display: true, position: 'bottom', labels: { color: '#64748b' } } }
            }
        });
    }

    function initShapChart(expl) {
        const ctx = document.getElementById('shapChart').getContext('2d');
        if(charts.shap) charts.shap.destroy();
        charts.shap = new Chart(ctx, {
            type: 'bar',
            indexAxis: 'y',
            data: {
                labels: expl.map(e => e.feature),
                datasets: [{
                    data: expl.map(e => e.impact === 'increases load' ? e.importance : -e.importance),
                    backgroundColor: expl.map(e => e.impact === 'increases load' ? '#ff3b30' : '#00ff88')
                }]
            },
            options: chartOptions()
        });
    }

    function initHistoryCharts(data) {
        // Confidence Line
        const ctxConf = document.getElementById('confidenceChart').getContext('2d');
        if(charts.conf) charts.conf.destroy();
        charts.conf = new Chart(ctxConf, {
            type: 'line',
            data: { labels: data.map((_, i) => i).reverse(), datasets: [{ label: 'Confidence', data: data.map(h => h.confidence).reverse(), borderColor: '#7000ff' }] },
            options: chartOptions()
        });

        // Demand Pie
        const ctxPie = document.getElementById('demandPieChart').getContext('2d');
        if(charts.pie) charts.pie.destroy();
        const counts = data.reduce((acc, h) => { acc[h.usage_level] = (acc[h.usage_level] || 0) + 1; return acc; }, {});
        charts.pie = new Chart(ctxPie, {
            type: 'doughnut',
            data: { labels: Object.keys(counts), datasets: [{ data: Object.values(counts), backgroundColor: ['#00ff88', '#ff9500', '#ff3b30'] }] },
            options: { ...chartOptions(), plugins: { legend: { display: true, position: 'bottom' } } }
        });
    }

    function chartOptions() {
        return {
            responsive: true, maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: { x: { grid: { display: false }, ticks: { color: '#94a3b8' } }, y: { grid: { color: 'rgba(0,0,0,0.05)' }, ticks: { color: '#94a3b8' } } }
        };
    }
});
