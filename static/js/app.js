/**
 * Silica Gel Phase & Color Detector - Frontend Controller
 * Matches exact UI layout:
 * - Centered preview box with "✕ Change Photo"
 * - Clean "Detection Result" card:
 *     1. Gel Type (e.g. Blue Silica Gel)
 *     2. Current Phase (e.g. Semi Saturated badge)
 *     3. Current Colour (circle swatch + Purple/Violet/Mauve (#a0939c))
 * - Seamless URL & Pill model switching (?model=v1 or ?model=v2)
 * - Optional collapsible diagnostics panel
 */

document.addEventListener('DOMContentLoaded', () => {
    // Model Selection Elements
    const btnModelV1 = document.getElementById('btn-model-v1');
    const btnModelV2 = document.getElementById('btn-model-v2');

    // Upload & Preview Elements
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('file-input');
    const uploadPrompt = document.getElementById('upload-prompt');
    const previewBox = document.getElementById('preview-box');
    const previewImg = document.getElementById('preview-img');
    const btnClear = document.getElementById('btn-clear');
    
    // Result Elements
    const loadingBox = document.getElementById('loading-box');
    const loadingText = document.getElementById('loading-text');
    const resultCard = document.getElementById('result-card');
    
    const valGelType = document.getElementById('val-gel-type');
    const valPhase = document.getElementById('val-phase');
    const valColorCircle = document.getElementById('val-color-circle');
    const valColorName = document.getElementById('val-color-name');

    // Optional Diagnostics Elements
    const btnToggleDiag = document.getElementById('btn-toggle-diagnostics');
    const diagPanel = document.getElementById('diagnostics-panel');
    const diagArrow = document.getElementById('diag-toggle-arrow');
    const resModelBadge = document.getElementById('res-model-badge');
    const resModelMeta = document.getElementById('res-model-meta');
    const zoneTopState = document.getElementById('zone-top-state');
    const zoneMidState = document.getElementById('zone-mid-state');
    const zoneBotState = document.getElementById('zone-bot-state');
    const valSatPct = document.getElementById('val-saturation-pct');
    const valSatFill = document.getElementById('val-saturation-fill');
    const recTitle = document.getElementById('rec-title');
    const recDesc = document.getElementById('rec-desc');
    const recAction = document.getElementById('rec-action');

    // State
    let currentModelVersion = 'v1';
    let currentFile = null;

    // -------------------------------------------------------------------------
    // 1. Model Selection Controller (?model=v1 or ?model=v2)
    // -------------------------------------------------------------------------
    function detectInitialModel() {
        const urlParams = new URLSearchParams(window.location.search);
        const modelQuery = urlParams.get('model');
        const pathname = window.location.pathname.toLowerCase();

        if (modelQuery === 'v2' || pathname === '/v2') {
            return 'v2';
        }
        return 'v1';
    }

    function setModelVersion(version, triggerReanalysis = true) {
        currentModelVersion = version === 'v2' ? 'v2' : 'v1';

        if (btnModelV1 && btnModelV2) {
            btnModelV1.classList.toggle('active', currentModelVersion === 'v1');
            btnModelV2.classList.toggle('active', currentModelVersion === 'v2');
        }

        // Update URL query string without reloading page
        const newUrl = new URL(window.location.href);
        newUrl.searchParams.set('model', currentModelVersion);
        window.history.replaceState({ model: currentModelVersion }, '', newUrl.toString());

        // Re-analyze current file if loaded
        if (triggerReanalysis && currentFile) {
            analyzePhoto(currentFile);
        }
    }

    currentModelVersion = detectInitialModel();
    setModelVersion(currentModelVersion, false);

    if (btnModelV1) {
        btnModelV1.addEventListener('click', (e) => {
            e.stopPropagation();
            if (currentModelVersion !== 'v1') setModelVersion('v1', true);
        });
    }

    if (btnModelV2) {
        btnModelV2.addEventListener('click', (e) => {
            e.stopPropagation();
            if (currentModelVersion !== 'v2') setModelVersion('v2', true);
        });
    }

    // -------------------------------------------------------------------------
    // 2. Upload & Click Handlers
    // -------------------------------------------------------------------------
    dropzone.addEventListener('click', (e) => {
        if (e.target !== btnClear && !previewBox.contains(e.target)) {
            fileInput.click();
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files[0]) {
            handleFile(e.target.files[0]);
        }
    });

    btnClear.addEventListener('click', (e) => {
        e.stopPropagation();
        resetUI();
    });

    // Drag and Drop
    ['dragenter', 'dragover'].forEach(event => {
        dropzone.addEventListener(event, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.add('drag-active');
        });
    });

    ['dragleave', 'drop'].forEach(event => {
        dropzone.addEventListener(event, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.remove('drag-active');
        });
    });

    dropzone.addEventListener('drop', (e) => {
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    // Clipboard Paste (Ctrl+V)
    window.addEventListener('paste', (e) => {
        if (e.clipboardData && e.clipboardData.items) {
            for (let item of e.clipboardData.items) {
                if (item.type.startsWith('image/')) {
                    handleFile(item.getAsFile());
                    break;
                }
            }
        }
    });

    function handleFile(file) {
        if (!file || !file.type.startsWith('image/')) {
            alert('Please select an image file (PNG, JPG, JPEG).');
            return;
        }

        currentFile = file;
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImg.src = e.target.result;
            uploadPrompt.classList.add('hidden');
            previewBox.classList.remove('hidden');

            analyzePhoto(file);
        };
        reader.readAsDataURL(file);
    }

    // -------------------------------------------------------------------------
    // 3. API Communication
    // -------------------------------------------------------------------------
    async function analyzePhoto(file) {
        loadingBox.classList.remove('hidden');
        resultCard.classList.add('hidden');

        if (loadingText) {
            loadingText.textContent = currentModelVersion === 'v2'
                ? 'Running Model v2 (Tri-Hybrid Ensemble)...'
                : 'Analyzing photo...';
        }

        try {
            const formData = new FormData();
            formData.append('file', file);
            formData.append('model_version', currentModelVersion);

            const res = await fetch(`/api/predict?model=${currentModelVersion}`, {
                method: 'POST',
                body: formData
            });

            const data = await res.json();
            if (!res.ok || !data.success) {
                throw new Error(data.error || 'Failed to analyze photo');
            }

            renderOutput(data.result);
        } catch (err) {
            console.error('Error:', err);
            alert(`Analysis failed: ${err.message}`);
        } finally {
            loadingBox.classList.add('hidden');
        }
    }

    // -------------------------------------------------------------------------
    // 4. Result Rendering (Exact match to screenshot)
    // -------------------------------------------------------------------------
    function renderOutput(result) {
        resultCard.classList.remove('hidden');

        // 1. Gel Type
        valGelType.textContent = `${result.gel_type} Silica Gel`;

        // 2. Current Phase (Unsaturated / Semi Saturated / Saturated)
        let phaseClean = 'Unsaturated';
        let phaseClass = 'phase-unsaturated';
        const condLower = (result.condition || '').toLowerCase();

        if (condLower.includes('semi')) {
            phaseClean = 'Semi Saturated';
            phaseClass = 'phase-semi-saturated';
        } else if (condLower.includes('saturated') && !condLower.includes('unsaturated')) {
            phaseClean = 'Saturated';
            phaseClass = 'phase-saturated';
        } else {
            phaseClean = 'Unsaturated';
            phaseClass = 'phase-unsaturated';
        }

        valPhase.textContent = phaseClean;
        valPhase.className = `value phase-badge ${phaseClass}`;

        // 3. Current Colour: circle swatch + Purple/Violet/Mauve (#a0939c)
        const hex = result.dominant_color?.hex || '#ffffff';
        valColorCircle.style.backgroundColor = hex;

        let colorDesc = result.characteristic_color || '';
        valColorName.textContent = `${colorDesc} (${hex})`;

        // 4. Update Collapsible Diagnostics (if inspected)
        const meta = result.model_telemetry || {};
        if (resModelBadge) resModelBadge.textContent = meta.short_name || `Model ${result.model_version?.toUpperCase()}`;
        if (resModelMeta) resModelMeta.textContent = `${meta.parameters || ''} • ${meta.latency || ''}`;

        if (result.zonal_analysis && result.zonal_analysis.zones) {
            const zones = result.zonal_analysis.zones;
            if (zones[0] && zoneTopState) zoneTopState.textContent = zones[0].condition;
            if (zones[1] && zoneMidState) zoneMidState.textContent = zones[1].condition;
            if (zones[2] && zoneBotState) zoneBotState.textContent = zones[2].condition;

            const satPct = result.zonal_analysis.verdict?.saturation_pct || 0;
            if (valSatPct) valSatPct.textContent = `${satPct}%`;
            if (valSatFill) valSatFill.style.width = `${satPct}%`;
        }

        if (result.recommendation) {
            if (recTitle) recTitle.textContent = result.recommendation.status_title || 'Status:';
            if (recDesc) recDesc.textContent = result.recommendation.description || '';
            if (recAction) recAction.textContent = result.recommendation.action ? `Action: ${result.recommendation.action}` : '';
        }
    }

    // Toggle Collapsible Diagnostics
    if (btnToggleDiag && diagPanel) {
        btnToggleDiag.addEventListener('click', () => {
            const isHidden = diagPanel.classList.toggle('hidden');
            if (diagArrow) diagArrow.classList.toggle('open', !isHidden);
        });
    }

    function resetUI() {
        fileInput.value = '';
        currentFile = null;
        previewImg.src = '';
        uploadPrompt.classList.remove('hidden');
        previewBox.classList.add('hidden');
        loadingBox.classList.add('hidden');
        resultCard.classList.add('hidden');
    }
});
