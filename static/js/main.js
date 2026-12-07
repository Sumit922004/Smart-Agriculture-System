/**
 * Smart Agriculture Prediction System Client-Side Helpers
 */

document.addEventListener('DOMContentLoaded', function() {
    // Enable Bootstrap tooltips if any
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });
});

/**
 * Returns the CSRF token base.html renders into a <meta> tag, for any
 * fetch() that POSTs -- Flask-WTF's CSRFProtect checks this header on
 * every state-changing request, including JSON API calls that don't
 * have an HTML <form> to carry a hidden csrf_token input.
 */
function getCsrfToken() {
    const meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute('content') : '';
}

/**
 * Soil Report Photo Scan
 * Uploads a photographed soil test report to the Gemini-vision-backed OCR
 * endpoint and auto-fills the N/P/K/pH fields on the current form.
 */
function scanSoilReport() {
    const fileInput = document.getElementById('soil-report-file');
    const statusEl = document.getElementById('soil-report-status');
    const scanBtn = document.getElementById('soil-report-scan-btn');

    if (!fileInput.files || fileInput.files.length === 0) {
        statusEl.innerHTML = `<span class="text-danger">${T('Please choose a photo first.')}</span>`;
        return;
    }

    const formData = new FormData();
    formData.append('soil_image', fileInput.files[0]);

    scanBtn.disabled = true;
    statusEl.innerHTML = `<span class="text-muted"><span class="spinner-border spinner-border-sm"></span> ${T('Reading report...')}</span>`;

    fetch('/api/soil-report-ocr', { method: 'POST', headers: { 'X-CSRFToken': getCsrfToken() }, body: formData })
        .then(response => response.json())
        .then(data => {
            scanBtn.disabled = false;

            if (data.error) {
                statusEl.innerHTML = `<span class="text-danger">${data.error}</span>`;
                return;
            }

            let filled = [];
            const fieldMap = { N: 'nitrogen', P: 'phosphorus', K: 'potassium', ph: 'ph' };
            for (const key in fieldMap) {
                const value = data[key];
                const input = document.getElementById(fieldMap[key]);
                if (value !== null && value !== undefined && input) {
                    input.value = value;
                    filled.push(fieldMap[key]);
                }
            }

            if (filled.length > 0) {
                statusEl.innerHTML = `<span class="text-success"><i class="fa-solid fa-circle-check"></i> ${T('Filled:')} ${filled.join(', ')}. ${T('Please double-check before submitting.')}</span>`;
            } else {
                statusEl.innerHTML = `<span class="text-warning">${T('Could not read any values from this photo. Please enter them manually.')}</span>`;
            }
        })
        .catch(error => {
            console.error('Soil report OCR error:', error);
            scanBtn.disabled = false;
            statusEl.innerHTML = `<span class="text-danger">${T('Network error while scanning. Please try again or enter values manually.')}</span>`;
        });
}

/**
 * Speech Recognition for Voice Input
 * Automatically parses text/numbers and writes to targeted form fields.
 * Recognition locale follows the user's selected app language (window.APP_LANG,
 * set by base.html from the session), e.g. hi-IN, ta-IN.
 */

// Speech recognition in Indian languages often returns the language's own digits
// (Devanagari ५०, Tamil ௫௦, ...). Convert every Indic digit block to 0-9.
const INDIC_DIGIT_ZEROS = [0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6, 0x0D66];
function toAsciiDigits(text) {
    return text.replace(/[\u0966-\u096F\u09E6-\u09EF\u0A66-\u0A6F\u0AE6-\u0AEF\u0B66-\u0B6F\u0BE6-\u0BEF\u0C66-\u0C6F\u0CE6-\u0CEF\u0D66-\u0D6F]/g, function (ch) {
        const code = ch.charCodeAt(0);
        const zero = INDIC_DIGIT_ZEROS.find(z => code >= z && code <= z + 9);
        return String(code - zero);
    });
}

function startVoiceInput(fieldId, autoSend) {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
        alert(T('Your browser does not support voice input. Please try Chrome or Edge.'));
        return;
    }

    const input = document.getElementById(fieldId);
    if (!input) return;

    // Find microphone button element
    const btn = input.nextElementSibling;

    const recognition = new SpeechRecognition();
    const appLang = window.APP_LANG || 'en';
    recognition.lang = appLang + '-IN';
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;

    if (btn && btn.classList.contains('voice-btn')) {
        btn.classList.add('listening');
    }

    recognition.start();

    recognition.onresult = function(event) {
        let transcript = event.results[0][0].transcript.trim();
        console.log(`Voice Input for ${fieldId}: "${transcript}"`);

        // Parse numerical values if input is a number field
        if (input.type === 'number') {
            // Remove comma separators and convert text numbers if spoken (like "two hundred")
            let text = toAsciiDigits(transcript).toLowerCase();

            // Basic number word mapping
            const wordToNum = {
                'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
                'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10
            };

            if (wordToNum[text] !== undefined) {
                input.value = wordToNum[text];
            } else {
                // Regex extraction of digits/decimals
                let numbers = text.replace(/,/g, '').match(/[-+]?[0-9]*\.?[0-9]+/);
                if (numbers) {
                    input.value = parseFloat(numbers[0]);
                } else {
                    alert(`${T('Could not understand a number. Please say the number clearly.')} ("${transcript}")`);
                }
            }
        } else {
            // For general text inputs
            input.value = transcript;
        }

        // Trigger change event to fire any dynamic calculations
        input.dispatchEvent(new Event('change'));

        // Optionally auto-submit (used by the voice-first chatbot input)
        if (autoSend && input.value.trim() && typeof sendMessage === 'function') {
            sendMessage();
        }
    };

    recognition.onerror = function(e) {
        console.error("Speech Recognition Error:", e);
        if (btn) btn.classList.remove('listening');
    };

    recognition.onend = function() {
        if (btn) btn.classList.remove('listening');
    };
}

/**
 * Basic Markdown-to-HTML parser for chatbot response formatting.
 */
function parseMarkdown(text) {
    let html = text;

    // Parse Headers (###, ##, #)
    html = html.replace(/^### (.*$)/gim, '<h5 class="mt-3 font-weight-bold text-success">$1</h5>');
    html = html.replace(/^## (.*$)/gim, '<h4 class="mt-3 font-weight-bold">$1</h4>');
    html = html.replace(/^# (.*$)/gim, '<h3 class="mt-3">$1</h3>');

    // Parse Bold (**text**)
    html = html.replace(/\*\*(.*?)\*\*/gim, '<strong>$1</strong>');

    // Parse bullet points
    html = html.replace(/^\s*-\s+(.*$)/gim, '<li>$1</li>');
    // Wrap consecutive list items in <ul>
    // This is a simple regex grouping
    html = html.replace(/(<li>.*<\/li>)/gim, '<ul class="pl-3 my-2">$1</ul>');
    // Fix nested double <ul> wrappers
    html = html.replace(/<\/ul>\s*<ul class="pl-3 my-2">/gim, '');

    // Parse paragraphs / newlines
    html = html.replace(/\n\n/g, '</p><p>');
    html = html.replace(/\n/g, '<br>');

    return '<p>' + html + '</p>';
}

/**
 * AI Chatbot Client Side Submitter
 */
function sendMessage() {
    const chatInput = document.getElementById('chat-input');
    const chatMessages = document.getElementById('chat-messages');

    if (!chatInput || !chatMessages) return;

    const message = chatInput.value.trim();
    if (!message) return;

    // 1. Append User Message
    const userBubble = document.createElement('div');
    userBubble.className = 'chat-bubble user';
    userBubble.innerHTML = `<p>${escapeHTML(message)}</p>`;
    chatMessages.appendChild(userBubble);

    // Clear input
    chatInput.value = '';
    chatMessages.scrollTop = chatMessages.scrollHeight;

    // 2. Append Loading Placeholder for bot
    const botBubble = document.createElement('div');
    botBubble.className = 'chat-bubble bot';
    botBubble.id = 'bot-loading-placeholder';
    botBubble.innerHTML = `<div class="spinner-border spinner-border-sm text-success" role="status"></div> ${T('Analyzing query...')}`;
    chatMessages.appendChild(botBubble);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    // 3. Query REST API
    fetch('/api/chatbot', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
            'X-CSRFToken': getCsrfToken()
        },
        body: JSON.stringify({ message: message })
    })
    .then(response => response.json())
    .then(data => {
        // Remove loader and set parsed text
        const loader = document.getElementById('bot-loading-placeholder');
        if (loader) {
            loader.removeAttribute('id');
            loader.innerHTML = parseMarkdown(data.response);
            addListenButton(loader);
        }
        chatMessages.scrollTop = chatMessages.scrollHeight;
    })
    .catch(error => {
        console.error("Chatbot API Error:", error);
        const loader = document.getElementById('bot-loading-placeholder');
        if (loader) {
            loader.removeAttribute('id');
            loader.className = 'chat-bubble bot text-danger';
            loader.textContent = T('Sorry, I encountered an error. Please check your network connection.');
        }
    });
}

function escapeHTML(text) {
    const map = {
        '&': '&amp;',
        '<': '&lt;',
        '>': '&gt;',
        '"': '&quot;',
        "'": '&#039;'
    };
    return text.replace(/[&<>"']/g, function(m) { return map[m]; });
}

/**
 * Read aloud, in the farmer's language.
 * The server translates the text if needed and returns Google text-to-speech audio
 * (cached, so repeating the same advice is instant). Clicking the same button again stops it.
 */
let currentAudio = null, currentSpeakBtn = null;

function stopSpeaking() {
    if (currentAudio) { currentAudio.pause(); currentAudio = null; }
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    if (currentSpeakBtn) { currentSpeakBtn.classList.remove('speaking'); currentSpeakBtn = null; }
}

function speakText(text, btn) {
    const wasThisButton = btn && btn === currentSpeakBtn;
    stopSpeaking();
    text = (text || '').replace(/\s+/g, ' ').trim();
    if (!text || wasThisButton) return;
    if (btn) { currentSpeakBtn = btn; btn.classList.add('speaking'); }
    fetch('/api/speak', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-CSRFToken': getCsrfToken() },
        body: JSON.stringify({ text: text.slice(0, 1500), lang: window.APP_LANG || 'en' })
    })
    .then(res => { if (!res.ok) throw new Error('speak failed'); return res.blob(); })
    .then(blob => {
        if (btn && btn !== currentSpeakBtn) return;  // stopped, or another button started
        currentAudio = new Audio(URL.createObjectURL(blob));
        currentAudio.onended = stopSpeaking;
        return currentAudio.play();
    })
    .catch(() => {
        // Fall back to the browser's own voice, if it has one for this language.
        const code = window.APP_LANG || 'en';
        const voices = window.speechSynthesis ? window.speechSynthesis.getVoices() : [];
        if (voices.some(v => (v.lang || '').replace('_', '-').startsWith(code))) {
            const u = new SpeechSynthesisUtterance(text);
            u.lang = code + '-IN';
            u.onend = stopSpeaking;
            window.speechSynthesis.speak(u);
        } else {
            stopSpeaking();
            alert(T('Voice is not available right now. Please try again.'));
        }
    });
}

/** Visible text of an element, minus buttons, scripts and anything marked .no-listen. */
function readableText(el) {
    if (!el) return '';
    const copy = el.cloneNode(true);
    copy.querySelectorAll('button, script, style, select, input, textarea, canvas, .no-listen, .visually-hidden').forEach(n => n.remove());
    copy.querySelectorAll('br, p, div, li, h1, h2, h3, h4, h5, h6, tr').forEach(n => n.append('. '));
    return copy.textContent.replace(/\s+/g, ' ').replace(/(\s*[.:]\s*){2,}/g, '. ').trim();
}

/** <button data-listen="#selector"> reads that element aloud. */
document.addEventListener('click', function (e) {
    const btn = e.target.closest('[data-listen]');
    if (!btn) return;
    e.preventDefault();
    speakText(readableText(document.querySelector(btn.dataset.listen)), btn);
});

function addListenButton(container) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'btn btn-link btn-sm p-0 ms-1 listen-btn';
    b.title = T('Listen');
    b.innerHTML = '<i class="fa-solid fa-volume-high"></i>';
    b.addEventListener('click', () => speakText(readableText(container), b));
    container.appendChild(b);
}
