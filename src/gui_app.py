import sys
import os
import torch
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QTextEdit, QLineEdit, 
                             QPushButton, QGraphicsDropShadowEffect)
from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QFont, QColor, QPalette, QLinearGradient, QBrush

from src.tokenizer import CharacterTokenizer
from src.model import GPT
from src.generate import generate_text
from src.config import DEVICE

# A high-end dark, glowing premium UI style inspired by the user's reference image.
CSS_STYLE = """
QMainWindow {
    background-color: #020813;
}
QWidget#mainContainer {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #020b1c, stop:0.5 #051838, stop:1 #020813);
}
QLabel#titleLabel {
    color: #ffffff;
    font-size: 36px;
    font-weight: 800;
    font-family: 'Outfit', 'Inter', 'Segoe UI';
}
QLabel#subtitleLabel {
    color: #8fa3c7;
    font-size: 14px;
    font-family: 'Segoe UI';
}
QTextEdit#terminalView {
    background-color: #0b0f19;
    border: 1px solid #1e293b;
    border-radius: 12px;
    color: #38bdf8;
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 13px;
    padding: 16px;
}
QLineEdit#promptInput {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 8px;
    color: #f8fafc;
    font-family: 'Segoe UI';
    font-size: 14px;
    padding: 10px 14px;
}
QLineEdit#promptInput:focus {
    border: 1px solid #38bdf8;
}
QPushButton#actionButton {
    background-color: #ffffff;
    color: #0f172a;
    border-radius: 8px;
    font-family: 'Segoe UI';
    font-size: 14px;
    font-weight: bold;
    padding: 10px 20px;
}
QPushButton#actionButton:hover {
    background-color: #e2e8f0;
}
"""

class ModernChatWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LLM Shakespeare Playground")
        self.resize(950, 680)
        
        # Load model structure & Tokenizer
        from src.config import DATASET_PATH
        with open(DATASET_PATH, "r", encoding="utf-8") as f:
            text = f.read()

        self.checkpoint_path = "model_checkpoint.pt"
        self.tokenizer_path = "bpe_tokenizer.pkl"
        
        if os.path.exists(self.tokenizer_path):
            import pickle
            with open(self.tokenizer_path, "rb") as tf:
                self.tokenizer = pickle.load(tf)
        else:
            self.tokenizer = CharacterTokenizer(text)
        
        vocab_size = self.tokenizer.vocab_size
        embed_dim = 256
        block_size = 128
        num_heads = 8
        num_blocks = 4
        
        if os.path.exists(self.checkpoint_path):
            checkpoint = torch.load(self.checkpoint_path, map_location=DEVICE)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                vocab_size = checkpoint.get('vocab_size', vocab_size)
                embed_dim = checkpoint.get('embed_dim', embed_dim)
                block_size = checkpoint.get('block_size', block_size)
                num_heads = checkpoint.get('num_heads', num_heads)
                num_blocks = checkpoint.get('num_blocks', num_blocks)
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint
                
            self.model = GPT(
                vocab_size=vocab_size,
                embed_dim=embed_dim,
                block_size=block_size,
                num_heads=num_heads,
                num_blocks=num_blocks,
                use_swiglu=True
            )
            self.model.load_state_dict(state_dict)
            self.trained = True
        else:
            self.model = GPT(
                vocab_size=vocab_size,
                embed_dim=128,
                block_size=64,
                num_heads=4,
                num_blocks=3,
                use_swiglu=False
            )
            self.trained = False
            
        self.model.to(DEVICE)
        self.init_ui()

    def init_ui(self):
        # Set central widget
        container = QWidget()
        container.setObjectName("mainContainer")
        self.setCentralWidget(container)
        
        # Layouts
        main_layout = QVBoxLayout(container)
        main_layout.setContentsMargins(40, 40, 40, 40)
        main_layout.setSpacing(20)
        
        # Header / Logo Row
        logo_label = QLabel("MagLLM")
        logo_label.setStyleSheet("color: #38bdf8; font-weight: bold; font-size: 16px;")
        main_layout.addWidget(logo_label, alignment=Qt.AlignLeft)
        
        # Main Hero Title
        title_label = QLabel("Beyond Shakespeare")
        title_label.setObjectName("titleLabel")
        title_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title_label)
        
        # Subtitle description
        subtitle_label = QLabel(
            "Integrate Shakespearean LLMs effortlessly. Write a starting prompt and see \n"
            "predictive generation autocomplete your lines."
        )
        subtitle_label.setObjectName("subtitleLabel")
        subtitle_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(subtitle_label)
        
        # Terminal Editor (Looks like the reference image console window)
        self.terminal = QTextEdit()
        self.terminal.setObjectName("terminalView")
        self.terminal.setReadOnly(True)
        
        status_text = "Trained weights loaded. Ready." if self.trained else "WARNING: Untrained weights. Run 'python src/train.py' first!"
        self.terminal.setText(
            "1   Last login: Thu Jul 16, 2026 on console\n"
            "2   * Model: GPT-Decoder (128d, 3-Blocks, 4-Heads)\n"
            "3   * Vocab size: 69 tokens\n"
            f"4   * Status: {status_text}\n\n"
        )
        
        # Apply premium shadow effect to terminal
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(25)
        shadow.setColor(QColor(0, 186, 255, 45))
        shadow.setOffset(0, 8)
        self.terminal.setGraphicsEffect(shadow)
        
        main_layout.addWidget(self.terminal)
        
        # Input Controls Row
        input_layout = QHBoxLayout()
        input_layout.setSpacing(10)
        
        self.input_field = QLineEdit()
        self.input_field.setObjectName("promptInput")
        self.input_field.setPlaceholderText("Enter your prompt (e.g. 'ROMEO:\n')...")
        self.input_field.returnPressed.connect(self.generate_completion)
        
        self.btn = QPushButton("Generate")
        self.btn.setObjectName("actionButton")
        self.btn.clicked.connect(self.generate_completion)
        
        input_layout.addWidget(self.input_field, 4)
        input_layout.addWidget(self.btn, 1)
        
        main_layout.addLayout(input_layout)
        
        # Apply CSS
        self.setStyleSheet(CSS_STYLE)

    def generate_completion(self):
        prompt = self.input_field.text()
        if not prompt.strip():
            return
            
        self.terminal.append(f"\n>> {prompt}\n")
        self.input_field.clear()
        
        # Generate text
        prompt_ids = torch.tensor([self.tokenizer.encode(prompt)], dtype=torch.long, device=DEVICE)
        completed_ids = generate_text(
            model=self.model,
            idx=prompt_ids,
            max_new_tokens=100,
            block_size=64,
            strategy="sample",
            temperature=0.8,
            top_k=10,
            top_p=0.9
        )
        
        completion = self.tokenizer.decode(completed_ids[0].tolist())
        self.terminal.append(completion + "\n")

def run_app():
    app = QApplication(sys.argv)
    window = ModernChatWindow()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    run_app()
