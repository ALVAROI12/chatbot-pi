"""Flask web interface for the chatbot."""
from flask import Flask, render_template_string, request, Response, jsonify
import json

# HTML template with embedded CSS and JS
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Edge Chatbot</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #1a1a2e;
            color: #eee;
            min-height: 100vh;
            display: flex;
            flex-direction: column;
        }
        .header {
            background: #16213e;
            padding: 1rem;
            text-align: center;
            border-bottom: 1px solid #0f3460;
        }
        .header h1 { font-size: 1.5rem; color: #e94560; }
        .header .info { font-size: 0.85rem; color: #888; margin-top: 0.5rem; }
        .chat-container {
            flex: 1;
            max-width: 800px;
            margin: 0 auto;
            width: 100%;
            padding: 1rem;
            display: flex;
            flex-direction: column;
        }
        .messages {
            flex: 1;
            overflow-y: auto;
            padding: 1rem 0;
        }
        .message {
            margin-bottom: 1rem;
            padding: 0.75rem 1rem;
            border-radius: 12px;
            max-width: 85%;
            word-wrap: break-word;
        }
        .message.user {
            background: #0f3460;
            margin-left: auto;
        }
        .message.assistant {
            background: #16213e;
            border: 1px solid #0f3460;
        }
        .message .label {
            font-size: 0.75rem;
            color: #888;
            margin-bottom: 0.25rem;
        }
        .input-area {
            display: flex;
            gap: 0.5rem;
            padding: 1rem;
            background: #16213e;
            border-radius: 12px;
        }
        .input-area input {
            flex: 1;
            padding: 0.75rem 1rem;
            border: none;
            border-radius: 8px;
            background: #1a1a2e;
            color: #eee;
            font-size: 1rem;
        }
        .input-area input:focus { outline: 2px solid #e94560; }
        .input-area button {
            padding: 0.75rem 1.5rem;
            border: none;
            border-radius: 8px;
            background: #e94560;
            color: white;
            font-size: 1rem;
            cursor: pointer;
            transition: background 0.2s;
        }
        .input-area button:hover { background: #c73e54; }
        .input-area button:disabled { background: #555; cursor: not-allowed; }
        .stats {
            display: flex;
            gap: 1rem;
            justify-content: center;
            padding: 0.5rem;
            font-size: 0.8rem;
            color: #888;
        }
        .stats span { background: #16213e; padding: 0.25rem 0.75rem; border-radius: 4px; }
        .typing { opacity: 0.7; }
        .typing::after {
            content: '...';
            animation: dots 1.5s infinite;
        }
        @keyframes dots {
            0%, 20% { content: '.'; }
            40% { content: '..'; }
            60%, 100% { content: '...'; }
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>🤖 Edge Chatbot</h1>
        <div class="info">{{ model_name }} | Cache: {{ cache_type }} | Device: {{ device }}</div>
    </div>
    
    <div class="chat-container">
        <div class="messages" id="messages"></div>
        
        <div class="stats" id="stats">
            <span>Tokens/sec: <span id="tps">-</span></span>
            <span>Memory: <span id="mem">-</span> MB</span>
            <span>Cache: <span id="cache">-</span> MB</span>
        </div>
        
        <div class="input-area">
            <input type="text" id="userInput" placeholder="Type your message..." 
                   onkeypress="if(event.key==='Enter') sendMessage()">
            <button id="sendBtn" onclick="sendMessage()">Send</button>
        </div>
    </div>

    <script>
        const messagesDiv = document.getElementById('messages');
        const userInput = document.getElementById('userInput');
        const sendBtn = document.getElementById('sendBtn');
        
        function addMessage(content, isUser) {
            const div = document.createElement('div');
            div.className = `message ${isUser ? 'user' : 'assistant'}`;
            div.innerHTML = `<div class="label">${isUser ? 'You' : 'Assistant'}</div>${content}`;
            messagesDiv.appendChild(div);
            messagesDiv.scrollTop = messagesDiv.scrollHeight;
            return div;
        }
        
        async function sendMessage() {
            const text = userInput.value.trim();
            if (!text) return;
            
            userInput.value = '';
            sendBtn.disabled = true;
            
            addMessage(text, true);
            const responseDiv = addMessage('<span class="typing">Thinking</span>', false);
            
            try {
                const response = await fetch('/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ message: text })
                });
                
                const reader = response.body.getReader();
                const decoder = new TextDecoder();
                let fullResponse = '';
                
                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;
                    
                    const chunk = decoder.decode(value);
                    const lines = chunk.split('\\n');
                    
                    for (const line of lines) {
                        if (line.startsWith('data: ')) {
                            const data = JSON.parse(line.slice(6));
                            if (data.token) {
                                fullResponse += data.token;
                                responseDiv.innerHTML = `<div class="label">Assistant</div>${fullResponse}`;
                            }
                            if (data.stats) {
                                document.getElementById('tps').textContent = data.stats.tokens_per_sec?.toFixed(1) || '-';
                                document.getElementById('mem').textContent = data.stats.memory_mb?.toFixed(1) || '-';
                                document.getElementById('cache').textContent = data.stats.cache_mb?.toFixed(2) || '-';
                            }
                        }
                    }
                }
                
                messagesDiv.scrollTop = messagesDiv.scrollHeight;
            } catch (error) {
                responseDiv.innerHTML = `<div class="label">Assistant</div>Error: ${error.message}`;
            }
            
            sendBtn.disabled = false;
            userInput.focus();
        }
        
        // Initial stats fetch
        fetch('/stats').then(r => r.json()).then(data => {
            document.getElementById('mem').textContent = data.memory_mb?.toFixed(1) || '-';
            document.getElementById('cache').textContent = data.cache_mb?.toFixed(2) || '-';
        });
    </script>
</body>
</html>
"""


class WebInterface:
    """Flask-based web interface for the chatbot."""
    
    def __init__(self, engine, host: str = "0.0.0.0", port: int = 5000):
        self.engine = engine
        self.host = host
        self.port = port
        self.app = Flask(__name__)
        self._setup_routes()
        
    def _setup_routes(self):
        """Setup Flask routes."""
        
        @self.app.route('/')
        def index():
            return render_template_string(
                HTML_TEMPLATE,
                model_name=self.engine.model_name,
                cache_type=self.engine.cache_type,
                device=self.engine.device
            )
        
        @self.app.route('/chat', methods=['POST'])
        def chat():
            data = request.json
            user_message = data.get('message', '')
            
            if not user_message:
                return jsonify({'error': 'No message provided'}), 400
            
            prompt = f"User: {user_message}\nAssistant:"
            
            def generate():
                token_count = 0
                for token in self.engine.generate_stream(prompt, max_new_tokens=150):
                    token_count += 1
                    yield f"data: {json.dumps({'token': token})}\n\n"
                
                # Send final stats
                summary = self.engine.get_metrics_summary()
                cache_stats = self.engine.get_cache_stats()
                stats = {
                    'tokens_per_sec': summary.get('avg_tokens_per_sec', 0),
                    'memory_mb': summary.get('peak_memory_mb', 0),
                    'cache_mb': float(cache_stats.get('memory_mb', 0)) if cache_stats.get('memory_mb') != 'N/A' else 0
                }
                yield f"data: {json.dumps({'stats': stats})}\n\n"
            
            return Response(generate(), mimetype='text/event-stream')
        
        @self.app.route('/stats')
        def stats():
            summary = self.engine.get_metrics_summary()
            cache_stats = self.engine.get_cache_stats()
            return jsonify({
                'memory_mb': summary.get('peak_memory_mb', 0),
                'cache_mb': float(cache_stats.get('memory_mb', 0)) if cache_stats.get('memory_mb') != 'N/A' else 0,
                'tokens_per_sec': summary.get('avg_tokens_per_sec', 0)
            })
        
        @self.app.route('/clear', methods=['POST'])
        def clear():
            self.engine.reset_cache()
            return jsonify({'status': 'ok'})
    
    def run(self):
        """Start the web server."""
        print(f"\n🌐 Web interface running at http://{self.host}:{self.port}")
        print("Press Ctrl+C to stop\n")
        self.app.run(host=self.host, port=self.port, debug=False, threaded=True)


def run_web(engine, host: str = "0.0.0.0", port: int = 5000):
    """Helper function to run web interface."""
    web = WebInterface(engine, host, port)
    web.run()
