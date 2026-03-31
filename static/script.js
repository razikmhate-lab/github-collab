// Load stats on page load
window.addEventListener('DOMContentLoaded', loadStats);

async function loadStats() {
    try {
        const res = await fetch('/api/stats');
        const stats = await res.json();
        document.getElementById('stat-nodes').textContent = stats.total_nodes.toLocaleString();
        document.getElementById('stat-edges').textContent = stats.total_edges.toLocaleString();
        document.getElementById('stat-web').textContent = stats.web_devs.toLocaleString();
        document.getElementById('stat-ml').textContent = stats.ml_devs.toLocaleString();
    } catch (err) {
        console.error('Failed to load stats:', err);
    }
}

// Search for recommendations
async function getRecommendations() {
    const input = document.getElementById('user-id-input');
    const userId = parseInt(input.value);
    const resultsDiv = document.getElementById('results');
    const recsDiv = document.getElementById('recommendations');
    const userCard = document.getElementById('user-card');

    if (isNaN(userId)) {
        alert('Please enter a valid user ID');
        return;
    }

    // show loading
    resultsDiv.classList.remove('hidden');
    recsDiv.innerHTML = '<div class="loading">Finding collaborators...</div>';
    userCard.innerHTML = '';

    try {
        const res = await fetch('/api/recommend', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ user_id: userId, top_k: 5 })
        });

        const data = await res.json();

        if (data.error) {
            recsDiv.innerHTML = `<div class="error">${data.error}</div>`;
            return;
        }

        // show user info
        userCard.innerHTML = `
            <div class="user-icon">👤</div>
            <div class="user-info">
                <h4>Developer #${data.user.user_id}</h4>
                <span>${data.user.type}</span>
            </div>
        `;

        // show recommendations
        recsDiv.innerHTML = data.recommendations.map((rec, i) => `
            <div class="rec-card">
                <div class="rec-left">
                    <div class="rec-rank">#${i + 1}</div>
                    <div class="rec-details">
                        <h4>Developer #${rec.user_id}</h4>
                        <span>${rec.type}</span>
                    </div>
                </div>
                <div class="rec-score">${(rec.score * 100).toFixed(1)}% match</div>
            </div>
        `).join('');

    } catch (err) {
        recsDiv.innerHTML = `<div class="error">Something went wrong. Is the server running?</div>`;
        console.error(err);
    }
}

// Allow pressing Enter to search
document.addEventListener('DOMContentLoaded', function() {
    document.getElementById('user-id-input').addEventListener('keypress', function(e) {
        if (e.key === 'Enter') getRecommendations();
    });
});
