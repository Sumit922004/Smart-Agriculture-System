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
 * Speech Recognition for Voice Input
 * Automatically parses text/numbers and writes to targeted form fields.
 */
function startVoiceInput(fieldId) {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
        alert("Your browser does not support voice input. Please try Chrome or Edge.");
        return;
    }
    
    const input = document.getElementById(fieldId);
    if (!input) return;
    
    // Find microphone button element
    const btn = input.nextElementSibling;
    
    const recognition = new SpeechRecognition();
    recognition.lang = 'en-US'; // Default language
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
            let text = transcript.toLowerCase();
            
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
                    alert(`Could not convert "${transcript}" to a number. Please say numbers clearly.`);
                }
            }
        } else {
            // For general text inputs
            input.value = transcript;
        }
        
        // Trigger change event to fire any dynamic calculations
        input.dispatchEvent(new Event('change'));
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
    botBubble.innerHTML = '<div class="spinner-border spinner-border-sm text-success" role="status"><span class="visually-hidden">Typing...</span></div> Analyzing query...';
    chatMessages.appendChild(botBubble);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    
    // 3. Query REST API
    fetch('/api/chatbot', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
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
        }
        chatMessages.scrollTop = chatMessages.scrollHeight;
    })
    .catch(error => {
        console.error("Chatbot API Error:", error);
        const loader = document.getElementById('bot-loading-placeholder');
        if (loader) {
            loader.removeAttribute('id');
            loader.className = 'chat-bubble bot text-danger';
            loader.innerHTML = "Sorry, I encountered an error. Please check your network connection.";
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
