/* =========================================================
   RanVision AI — interaksi UI
   ========================================================= */

const VIEWS = ['klasifikasi', 'performa', 'panduan'];
const isMobile = () => window.innerWidth <= 768;

/* ---------- Sidebar ---------- */
function toggleSidebar() {
    const sidebar = document.getElementById('sidebar');
    const btn = document.getElementById('sidebar-toggle-btn');
    const icon = document.getElementById('sidebar-toggle-icon');

    if (isMobile()) {
        const open = sidebar.classList.toggle('open');
        document.getElementById('sidebar-backdrop').classList.toggle('show', open);
        return;
    }

    const rail = sidebar.classList.toggle('is-rail');
    btn.setAttribute('aria-expanded', String(!rail));
    btn.setAttribute('aria-label', rail ? 'Perluas sidebar' : 'Ciutkan sidebar');
    icon.textContent = rail ? 'dock_to_left' : 'dock_to_right';
}

function closeMobileSidebar() {
    document.getElementById('sidebar').classList.remove('open');
    document.getElementById('sidebar-backdrop').classList.remove('show');
}

/* ---------- Pindah halaman ---------- */
function switchView(viewId, element) {
    if (!VIEWS.includes(viewId)) viewId = 'klasifikasi';

    document.querySelectorAll('.view-section').forEach(s => s.classList.remove('active-view'));
    const target = document.getElementById('view-' + viewId);
    if (target) target.classList.add('active-view');

    document.querySelectorAll('.sidebar-nav .nav-item').forEach(item => {
        const active = item.dataset.target === viewId;
        item.classList.toggle('active', active);
        if (active) item.setAttribute('aria-current', 'page'); else item.removeAttribute('aria-current');
        // ikon terisi hanya untuk menu aktif (sesuai desain)
        item.querySelector('.material-symbols-outlined').classList.toggle('icon-fill', active);
    });

    if (isMobile()) closeMobileSidebar();

    if (history.replaceState) history.replaceState(null, '', '#' + viewId);
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

/* ---------- Data contoh gambar (dari desain) ---------- */
const SAMPLES = {
    plastic: {
        image: '/static/images/botol-plastik.jpg',
        alt: 'Contoh foto botol plastik teranalisis',
        category: 'Plastik (Anorganik)',
        confidence: '96.4% Confidence',
        latency: '42 ms',
        probs: [['Plastik', 96.4], ['Kaca', 1.4], ['Kertas', 0.9], ['Kardus', 0.6], ['Logam', 0.4], ['Sampah Lainnya', 0.3]],
        tip: 'Bilas botol, remukkan untuk menghemat ruang, dan masukkan ke tempat sampah daur ulang warna kuning.'
    },
    cardboard: {
        image: '/static/images/kardus.jpg',
        alt: 'Contoh foto kardus bekas teranalisis',
        category: 'Kardus (Anorganik)',
        confidence: '94.8% Confidence',
        latency: '39 ms',
        probs: [['Kardus', 94.8], ['Kertas', 2.7], ['Plastik', 1.1], ['Sampah Lainnya', 0.7], ['Logam', 0.4], ['Kaca', 0.3]],
        tip: 'Lipat kardus hingga pipih, lepas selotip plastik bila ada, lalu buang ke tempat sampah kertas warna biru.'
    },
    organic: {
        image: '/static/images/sisa-makanan.jpg',
        alt: 'Contoh foto sisa makanan teranalisis',
        category: 'Sampah Lainnya',
        confidence: '97.2% Confidence',
        latency: '44 ms',
        probs: [['Sampah Lainnya', 97.2], ['Kertas', 1.1], ['Plastik', 0.8], ['Kardus', 0.5], ['Kaca', 0.2], ['Logam', 0.2]],
        tip: 'Pisahkan dari kemasan plastik, lalu masukkan ke tempat sampah organik warna hijau atau olah menjadi kompos.'
    },
    metal: {
        image: '/static/images/kaleng.jpg',
        alt: 'Contoh foto kaleng aluminium teranalisis',
        category: 'Logam & Kaleng (Anorganik)',
        confidence: '95.1% Confidence',
        latency: '41 ms',
        probs: [['Logam', 95.1], ['Plastik', 2.2], ['Kaca', 1.3], ['Kertas', 0.6], ['Sampah Lainnya', 0.5], ['Kardus', 0.3]],
        tip: 'Kosongkan dan bilas sisa minuman di dalam kaleng, lalu serahkan ke bank sampah atau tempat sampah daur ulang.'
    }
};

function renderProbs(probs) {
    document.getElementById('probability-bars').innerHTML = probs.map(([label, value], i) => `
        <div class="prob-item${i === 0 ? ' primary' : ''}">
            <div class="prob-label"><span>${label}</span><span class="mono">${value.toFixed(1)}%</span></div>
            <div class="progress-bar"><div class="progress-fill" style="width:${value}%"></div></div>
        </div>`).join('');
}

function renderResult({ category, confidence, latency, tip, probs }) {
    document.getElementById('predicted-category-text').textContent = category;
    document.getElementById('confidence-text').textContent = confidence;
    document.getElementById('inference-time').textContent = latency;
    document.getElementById('recommendation-text').textContent = tip;
    renderProbs(probs);
}

function setPreview(src, alt) {
    const img = document.getElementById('preview-image');
    img.src = src;
    img.alt = alt;
}

/* ---------- Kirim gambar ke server Flask (/predict) ---------- */
let detectToken = 0;

function setBusy(busy) {
    const btn = document.getElementById('detect-btn');
    btn.disabled = busy;
    document.getElementById('result-card').classList.toggle('is-loading', busy);
    document.getElementById('inference-time').textContent = busy ? 'Menganalisis…' : document.getElementById('inference-time').textContent;
}

async function detectBlob(blob, filename) {
    const token = ++detectToken;
    setBusy(true);
    try {
        const form = new FormData();
        form.append('image', blob, filename || 'gambar.jpg');
        const res = await fetch('/predict', { method: 'POST', body: form });
        const data = await res.json();
        if (token !== detectToken) return null;            // ada permintaan lebih baru
        if (!res.ok) throw new Error(data.error || 'Gagal menganalisis gambar.');

        renderResult({
            category: data.kategori,
            confidence: data.confidence.toFixed(1) + '% Confidence',
            latency: data.latency_ms + ' ms' + (data.mode === 'demo' ? ' · demo' : ''),
            tip: data.rekomendasi,
            probs: data.probabilitas.map(p => [p.kelas, p.nilai])
        });
        return data;
    } catch (err) {
        if (token === detectToken) {
            document.getElementById('inference-time').textContent = 'Gagal';
            alert(err.message === 'Failed to fetch'
                ? 'Tidak dapat terhubung ke server. Jalankan aplikasi dengan: python app.py'
                : err.message);
        }
        return null;
    } finally {
        if (token === detectToken) setBusy(false);
    }
}

/* ---------- Contoh gambar ---------- */
async function renderSample(key) {
    const data = SAMPLES[key];
    if (!data) return;

    if (shownUrl && isBlobUrl(shownUrl)) URL.revokeObjectURL(shownUrl);
    shownUrl = null;
    setPreview(data.image, data.alt);
    document.querySelectorAll('.sample-item').forEach(btn => {
        btn.classList.toggle('active-sample', btn.dataset.sample === key);
    });

    // Coba prediksi sungguhan lewat server; jika server tidak tersedia pakai data contoh
    try {
        const blob = await (await fetch(data.image)).blob();
        const result = await detectBlob(blob, key + '.jpg');
        if (result) return;
    } catch (e) { /* lanjut ke data contoh */ }

    renderResult({
        category: data.category, confidence: data.confidence, latency: data.latency,
        tip: data.tip, probs: data.probs
    });
}

/* ---------- Modal pratinjau: gambar dipilih -> pratinjau -> Analisis ---------- */
let pending = null;      // gambar yang sedang dipratinjau {file, url, name, size, sampleKey}
let shownUrl = null;     // gambar yang sedang tampil di panel hasil

const isBlobUrl = u => typeof u === 'string' && u.startsWith('blob:');
const releaseUrl = u => { if (isBlobUrl(u) && u !== shownUrl) URL.revokeObjectURL(u); };

function formatSize(bytes) {
    if (bytes == null) return 'Contoh gambar';
    return bytes >= 1048576 ? (bytes / 1048576).toFixed(1) + ' MB' : Math.max(1, Math.round(bytes / 1024)) + ' KB';
}

function showPreviewModal() {
    if (!pending) return;
    document.getElementById('pv-image').src = pending.url;
    document.getElementById('pv-thumb').src = pending.url;
    document.getElementById('pv-name').textContent = pending.name;
    document.getElementById('pv-size').textContent = formatSize(pending.size);
    closePvMenu();
    document.getElementById('preview-modal').hidden = false;
    document.body.classList.add('modal-open');
    document.getElementById('pv-analyze').focus();
}

function hidePreviewModal() {
    document.getElementById('preview-modal').hidden = true;
    document.body.classList.remove('modal-open');
    closePvMenu();
}

function discardPending() {
    if (pending) releaseUrl(pending.url);
    pending = null;
    hidePreviewModal();
}

function setPending(next) {
    if (pending) releaseUrl(pending.url);
    pending = next;
    showPreviewModal();
}

/* Dipanggil dari galeri, kamera, drag & drop */
function previewFile(file) {
    if (!file) return;
    if (!/^image\/(jpeg|png)$/.test(file.type)) { alert('Format file tidak didukung. Gunakan JPG atau PNG.'); return; }
    setPending({ file, url: URL.createObjectURL(file), name: file.name, size: file.size, sampleKey: null });
}

function previewSample(key, label) {
    const data = SAMPLES[key];
    if (!data) return;
    setPending({ file: null, url: data.image, name: label + ' (contoh)', size: null, sampleKey: key });
}

function scrollToResult() {
    // Saat panel hasil berada di bawah panel input (HP / layar sempit), langsung geser ke hasil
    if (window.matchMedia('(max-width: 1100px)').matches) {
        document.getElementById('result-card').scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
}

function analyzePending() {
    if (!pending) return;
    const item = pending;
    pending = null;
    hidePreviewModal();
    scrollToResult();

    if (item.sampleKey) { renderSample(item.sampleKey); return; }

    if (shownUrl && shownUrl !== item.url && isBlobUrl(shownUrl)) URL.revokeObjectURL(shownUrl);
    shownUrl = item.url;
    setPreview(item.url, 'Gambar yang dianalisis: ' + item.name);
    document.querySelectorAll('.sample-item').forEach(b => b.classList.remove('active-sample'));
    detectBlob(item.file, item.name);
}

function closePvMenu() {
    const menu = document.getElementById('pv-menu');
    if (menu) menu.hidden = true;
    const btn = document.getElementById('pv-change');
    if (btn) btn.setAttribute('aria-expanded', 'false');
}

function initPreviewModal() {
    const change = document.getElementById('pv-change');
    const menu = document.getElementById('pv-menu');
    const wrap = document.getElementById('pv-change-wrap');

    change.addEventListener('click', () => {
        const open = menu.hidden;
        menu.hidden = !open;
        change.setAttribute('aria-expanded', String(open));
        if (open) menu.querySelector('.detect-option').focus();
    });
    document.addEventListener('click', e => { if (!menu.hidden && !wrap.contains(e.target)) closePvMenu(); });

    // Ganti gambar: pilih dari galeri (pratinjau tetap terbuka sampai file baru dipilih)
    document.getElementById('pv-opt-gallery').addEventListener('click', () => {
        closePvMenu();
        document.getElementById('gallery-input').click();
    });
    // Ganti gambar: ambil foto (modal pratinjau disembunyikan sementara)
    document.getElementById('pv-opt-camera').addEventListener('click', () => {
        closePvMenu();
        hidePreviewModal();
        openCamera();
    });

    document.getElementById('pv-analyze').addEventListener('click', analyzePending);
    document.getElementById('pv-trash').addEventListener('click', discardPending);
    document.getElementById('pv-close').addEventListener('click', discardPending);
    document.addEventListener('keydown', e => {
        if (e.key !== 'Escape') return;
        if (!menu.hidden) { closePvMenu(); return; }
        if (!document.getElementById('preview-modal').hidden) discardPending();
    });
}

/* ---------- Tombol Mulai Deteksi: Ambil Gambar / Pilih dari Galeri ---------- */
function initDetectMenu() {
    const wrap = document.getElementById('detect-wrap');
    const btn = document.getElementById('detect-btn');
    const menu = document.getElementById('detect-menu');

    const setOpen = open => {
        menu.hidden = !open;
        btn.setAttribute('aria-expanded', String(open));
        if (open) menu.querySelector('.detect-option').focus();
    };

    btn.addEventListener('click', () => setOpen(menu.hidden));
    document.addEventListener('click', e => { if (!menu.hidden && !wrap.contains(e.target)) setOpen(false); });
    document.addEventListener('keydown', e => {
        if (e.key === 'Escape' && !menu.hidden) { setOpen(false); btn.focus(); }
    });

    document.getElementById('opt-gallery').addEventListener('click', () => {
        setOpen(false);
        document.getElementById('gallery-input').click();
    });
    document.getElementById('opt-camera').addEventListener('click', () => {
        setOpen(false);
        openCamera();
    });

    // Foto dari input kamera bawaan (fallback / HP)
    const camInput = document.getElementById('camera-input');
    camInput.addEventListener('change', e => { previewFile(e.target.files && e.target.files[0]); e.target.value = ''; });
    camInput.addEventListener('cancel', () => { if (pending) showPreviewModal(); });

    document.getElementById('camera-close').addEventListener('click', closeCamera);
    document.getElementById('camera-modal').addEventListener('click', e => { if (e.target.id === 'camera-modal') closeCamera(); });
    document.addEventListener('keydown', e => { if (e.key === 'Escape') closeCamera(); });
    document.getElementById('camera-shoot').addEventListener('click', shootPhoto);
}

/* ---------- Kamera ---------- */
let cameraStream = null;

async function openCamera() {
    // Tanpa dukungan kamera langsung (mis. bukan HTTPS): pakai input kamera bawaan perangkat
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        document.getElementById('camera-input').click();
        return;
    }
    const modal = document.getElementById('camera-modal');
    const video = document.getElementById('camera-video');
    const err = document.getElementById('camera-error');
    err.hidden = true;
    document.getElementById('camera-shoot').disabled = false;
    modal.hidden = false;
    try {
        cameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' } }, audio: false });
        video.srcObject = cameraStream;
    } catch (e) {
        err.textContent = 'Kamera tidak dapat diakses. Izinkan akses kamera di browser, atau gunakan "Pilih dari Galeri".';
        err.hidden = false;
        document.getElementById('camera-shoot').disabled = true;
    }
}

function closeCamera() {
    const modal = document.getElementById('camera-modal');
    if (modal.hidden) return;
    if (cameraStream) { cameraStream.getTracks().forEach(t => t.stop()); cameraStream = null; }
    document.getElementById('camera-video').srcObject = null;
    modal.hidden = true;
    if (pending) showPreviewModal();   // batal ambil foto: kembali ke pratinjau sebelumnya
}

function shootPhoto() {
    const video = document.getElementById('camera-video');
    const canvas = document.getElementById('camera-canvas');
    if (!video.videoWidth) return;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    canvas.toBlob(blob => {
        if (blob) previewFile(new File([blob], 'foto-kamera.jpg', { type: 'image/jpeg' }));
        closeCamera();
    }, 'image/jpeg', 0.92);
}

/* ---------- Init ---------- */
document.addEventListener('DOMContentLoaded', () => {
    // Halaman awal dari hash (#performa, #panduan)
    const initial = location.hash.replace('#', '');
    if (VIEWS.includes(initial) && initial !== 'klasifikasi') switchView(initial);

    // Contoh gambar
    document.querySelectorAll('.sample-item').forEach(btn => {
        btn.addEventListener('click', () => previewSample(btn.dataset.sample, btn.querySelector('span').textContent.trim()));
    });

    // File input + drop
    const fileInput = document.getElementById('gallery-input');
    const dropzone = document.getElementById('dropzone-area');
    fileInput.addEventListener('change', e => { previewFile(e.target.files && e.target.files[0]); e.target.value = ''; });
    // Cegah browser membuka file bila dilepas di luar dropzone
    ['dragover', 'drop'].forEach(ev => window.addEventListener(ev, e => { if (!dropzone.contains(e.target)) e.preventDefault(); }));
    ['dragenter', 'dragover'].forEach(ev => dropzone.addEventListener(ev, e => {
        e.preventDefault(); dropzone.classList.add('is-dragover');
    }));
    ['dragleave', 'drop'].forEach(ev => dropzone.addEventListener(ev, e => {
        e.preventDefault(); dropzone.classList.remove('is-dragover');
    }));
    dropzone.addEventListener('drop', e => previewFile(e.dataTransfer.files && e.dataTransfer.files[0]));

    initDetectMenu();
    initPreviewModal();

    // Filter panduan
    const tabs = document.querySelectorAll('.tab');
    const cards = document.querySelectorAll('.guide-card');
    tabs.forEach(tab => {
        tab.addEventListener('click', () => {
            tabs.forEach(t => t.classList.toggle('active', t === tab));
            const f = tab.dataset.filter;
            cards.forEach(c => { c.hidden = !(f === 'all' || c.dataset.category === f); });
        });
    });
});

// Jika layar diperbesar kembali ke desktop, pastikan off-canvas mobile tertutup
window.addEventListener('resize', () => { if (!isMobile()) closeMobileSidebar(); });


/* Tombol menu mobile: sembunyi saat scroll turun, muncul lagi saat scroll naik (tidak menutupi konten) */
(function () {
    var btn = document.getElementById('mobile-menu-btn');
    if (!btn) return;
    var lastY = window.scrollY, ticking = false;
    window.addEventListener('scroll', function () {
        if (ticking) return;
        ticking = true;
        window.requestAnimationFrame(function () {
            var y = window.scrollY;
            if (y > lastY + 6 && y > 80) btn.classList.add('is-hidden');
            else if (y < lastY - 6 || y <= 80) btn.classList.remove('is-hidden');
            lastY = y;
            ticking = false;
        });
    }, { passive: true });
})();
