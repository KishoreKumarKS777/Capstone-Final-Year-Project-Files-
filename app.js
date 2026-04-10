const API = "http://127.0.0.1:8000";
let CURRENT_CASE = null;

document.getElementById('btnPredict').addEventListener('click', async () => {
  const file1 = document.getElementById('file1').files[0];
  const file2 = document.getElementById('file2').files[0];
  const file3 = document.getElementById('file3').files[0];
  const modality = document.getElementById('modality').value;

  if (!file1 || !file2 || !file3) {
    alert('Please upload exactly three images.');
    return;
  }

  const fd = new FormData();
  fd.append('images', file1);
  fd.append('images', file2);
  fd.append('images', file3);
  if (modality) fd.append('modality', modality);

  try {
    const r = await fetch(API + '/predict', { method: 'POST', body: fd });
    if (!r.ok) throw new Error('Server error');

    const j = await r.json();
    CURRENT_CASE = j.case_id;

    // Show results section
    document.getElementById('results').style.display = 'block';

    // Display Heatmaps
    const heatmapsDiv = document.getElementById('heatmaps');
    heatmapsDiv.innerHTML = j.heatmap_urls
      .map((url, idx) => url ? 
        `<img src="${API + url}" alt="Heatmap ${idx+1}" style="max-width: 320px; margin: 8px; border-radius: 8px; border: 1px solid #334155;"/>` 
        : `<p>Heatmap ${idx+1} not generated</p>`)
      .join('');

    // Display Predictions with Evidence (References)
    let predsHtml = '<h3 style="margin: 20px 0 12px; color: #5eead4;">AI Predictions & Evidence</h3>';

    j.predictions.forEach((p, i) => {
      const ev = p.evidence || {};
      predsHtml += `
        <div style="background:#1f2937; padding:18px; margin-bottom:16px; border-radius:10px; border-left:5px solid #5eead4;">
          <strong style="font-size:1.15rem; color:#67e8f9;">
            ${p.label}: ${(p.score * 100).toFixed(1)}%
          </strong>
          
          ${ev.heatmap_summary ? `
          <div style="margin-top:12px; font-size:0.96rem; line-height:1.6; color:#9ca3af;">
            <strong>Visual Basis:</strong> ${ev.heatmap_summary}<br>
            <strong>Attention Strength:</strong> ${ev.attention_strength || '—'}%<br>
            <strong>Key Features:</strong> ${ev.key_features ? ev.key_features.join(', ') : '—'}
          </div>` : ''}

          ${ev.clinical_note ? `
          <div style="margin-top:12px; padding:12px; background:#0f172a; border-radius:8px; font-style:italic; color:#e2e8f0;">
            ${ev.clinical_note}
          </div>` : ''}
        </div>`;
    });

    document.getElementById('preds').innerHTML = predsHtml;
    document.getElementById('review').style.display = 'block';

  } catch (err) {
    console.error(err);
    alert('Failed to get prediction. Check console for details.');
  }
});

// Submit Feedback
document.getElementById('btnSubmit').addEventListener('click', async () => {
  const accepted = document.getElementById('accepted').value.trim();
  if (!accepted) {
    alert('Please provide at least the accepted/corrected label.');
    return;
  }

  const payload = {
    case_id: CURRENT_CASE,
    accepted_label: accepted,
    severity: document.getElementById('severity').value || null,
    notes: document.getElementById('notes').value.trim() || null,
  };

  try {
    await fetch(API + '/feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    document.getElementById('report').style.display = 'block';
    loadReport();

  } catch (err) {
    alert('Failed to submit feedback.');
  }
});

// Updated Report Function with Evidence Support
async function loadReport() {
  try {
    const r = await fetch(API + `/report/${CURRENT_CASE}`);
    const j = await r.json();

    // Show raw JSON in the page
    document.getElementById('reportJson').textContent = JSON.stringify(j, null, 2);

    // Beautiful Popup Report
    const popup = window.open("", "MedVision_Report", "width=820,height=720,scrollbars=yes");
    const popupDoc = popup.document;

    popupDoc.write(`
      <!DOCTYPE html>
      <html>
      <head>
        <title>Case Report - ${j.case_id}</title>
        <style>
          body { font-family: 'Segoe UI', sans-serif; background: #0f172a; color: #e2e8f0; padding: 20px; line-height: 1.6; }
          .container { max-width: 780px; margin: auto; background: #1e2937; padding: 25px; border-radius: 12px; }
          h2 { color: #5eead4; border-bottom: 2px solid #334155; padding-bottom: 8px; }
          h3 { color: #67e8f9; margin-top: 20px; }
          img { max-width: 100%; border-radius: 8px; margin: 10px 0; border: 1px solid #475569; }
          .evidence { background: #0f172a; padding: 14px; border-radius: 8px; margin: 12px 0; }
          .section { margin-bottom: 30px; }
          ul { padding-left: 20px; }
        </style>
      </head>
      <body>
        <div class="container">
          <h2>MedVision Case Report</h2>
          <p><strong>Case ID:</strong> ${j.case_id}</p>

          <div class="section">
            <h3>📸 Original Images & AI Analysis</h3>
            ${j.image_paths.map((path, idx) => `
              <div>
                <strong>Image ${idx+1}:</strong><br>
                <img src="${API + path}" alt="Original ${idx+1}"/>
                ${j.ai.heatmaps && j.ai.heatmaps[idx] ? 
                  `<br><strong>Heatmap ${idx+1}:</strong><br>
                   <img src="${API + j.ai.heatmaps[idx]}" alt="Heatmap ${idx+1}"/>` : ''}
              </div>
            `).join('<hr style="border-color:#334155;">')}
          </div>

          <div class="section">
            <h3>🤖 AI Predictions with Evidence</h3>
            ${j.ai.predictions.map(p => {
              const ev = p.evidence || {};
              return `
                <div class="evidence">
                  <strong>${p.label}: ${(p.score * 100).toFixed(1)}%</strong><br>
                  ${ev.heatmap_summary ? `<strong>Visual Basis:</strong> ${ev.heatmap_summary}<br>` : ''}
                  ${ev.attention_strength ? `<strong>Attention Strength:</strong> ${ev.attention_strength}%<br>` : ''}
                  ${ev.key_features && ev.key_features.length ? 
                    `<strong>Key Features:</strong> ${ev.key_features.join(', ')}<br>` : ''}
                  ${ev.clinical_note ? `<em>${ev.clinical_note}</em>` : ''}
                </div>`;
            }).join('')}
          </div>

          ${j.human ? `
          <div class="section">
            <h3>🩺 Doctor Review</h3>
            <ul>
              <li><strong>Accepted Label:</strong> ${j.human.accepted_label}</li>
              <li><strong>Severity:</strong> ${j.human.severity || '—'}</li>
              <li><strong>Notes:</strong> ${j.human.notes || '—'}</li>
              <li><strong>Reviewed At:</strong> ${new Date(j.human.created_at).toLocaleString()}</li>
            </ul>
          </div>` : '<p>No doctor feedback yet.</p>'}
        </div>
      </body>
      </html>
    `);

  } catch (err) {
    console.error(err);
    alert('Failed to load report.');
  }
}