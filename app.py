# app.py - LOG FIX VERSION

import sys  # <--- EKLENDI: Konsol çıktısı için gerekli
from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import os
from werkzeug.utils import secure_filename
from backend import GreendeksAPI, load_questions_from_file
import pandas as pd
from io import BytesIO
import threading
import traceback
import logging

# Flask loglarını konsola yönlendir
logging.basicConfig(stream=sys.stdout, level=logging.INFO)

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

processing_state = {
    "status": "idle",
    "progress": 0,
    "message": "",
    "result": None,
    "error": None
}

def update_progress(percent, message):
    global processing_state
    processing_state["progress"] = percent
    processing_state["message"] = message
    
    # --- KRİTİK DÜZELTME BURADA ---
    # flush=True parametresi çıktıyı anında ekrana basar
    print(f"[{percent}%] {message}", flush=True) 
    sys.stdout.flush() # Tamponu temizleyip ekrana basmayı zorlar

def process_in_background(pdf_path, excel_path, form_path, web_url):
    global processing_state
    
    try:
        processing_state["status"] = "processing"
        processing_state["error"] = None
        update_progress(0, "Başlatılıyor...")
        
        with open(pdf_path, 'rb') as f:
            pdf_bytes = f.read()
        
        with open(excel_path, 'rb') as f:
            excel_bytes = f.read()
        
        with open(form_path, 'rb') as f:
            form_bytes = f.read()
        
        # Load questions
        questions = load_questions_from_file(form_bytes, os.path.basename(form_path))
        
        if not questions:
            raise Exception("Soru formu boş!")
        
        # Initialize API
        api = GreendeksAPI()
        
        # Process documents
        api.process_documents(
            pdf_bytes, os.path.basename(pdf_path),
            excel_bytes, os.path.basename(excel_path),
            web_url,
            progress_callback=update_progress
        )
        
        # Answer questions
        results = api.answer_questions(questions, progress_callback=update_progress)
        
        # Save
        df = pd.DataFrame(results)
        result_path = os.path.join(RESULTS_FOLDER, 'greendeks_sonuclar.xlsx')
        df.to_excel(result_path, index=False)
        
        # Stats
        success_count = sum(1 for r in results if r['status'] == 'success')
        total = len(results)
        success_rate = (success_count / total * 100) if total > 0 else 0
        
        confidences = [r['confidence'] for r in results if r['confidence'] > 0]
        avg_confidence = (sum(confidences) / len(confidences) * 100) if confidences else 0
        
        processing_state["status"] = "completed"
        processing_state["progress"] = 100
        processing_state["message"] = "✅ Tamamlandı!"
        processing_state["result"] = {
            "results": results,
            "success_count": success_count,
            "total_questions": total,
            "success_rate": success_rate,
            "avg_confidence": avg_confidence,
            "file_path": result_path
        }
        
        print("\n✅ TAMAMLANDI\n", flush=True)
        
    except Exception as e:
        print(f"\n❌ HATA: {str(e)}\n", flush=True)
        traceback.print_exc()
        processing_state["status"] = "error"
        processing_state["error"] = str(e)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    global processing_state
    
    processing_state = {
        "status": "idle",
        "progress": 0,
        "message": "",
        "result": None,
        "error": None
    }
    
    try:
        pdf_file = request.files.get('pdf')
        excel_file = request.files.get('excel')
        form_file = request.files.get('form')
        web_url = request.form.get('url', '').strip()
        
        if not pdf_file or not excel_file or not form_file or not web_url:
            raise Exception("Tüm alanlar gerekli!")
        
        pdf_path = os.path.join(UPLOAD_FOLDER, secure_filename(pdf_file.filename))
        excel_path = os.path.join(UPLOAD_FOLDER, secure_filename(excel_file.filename))
        form_path = os.path.join(UPLOAD_FOLDER, secure_filename(form_file.filename))
        
        pdf_file.save(pdf_path)
        excel_file.save(excel_path)
        form_file.save(form_path)
        
        thread = threading.Thread(
            target=process_in_background,
            args=(pdf_path, excel_path, form_path, web_url),
            daemon=True
        )
        thread.start()
        
        return jsonify({"status": "started"})
        
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

@app.route('/progress')
def progress():
    return jsonify(processing_state)

@app.route('/download', methods=['POST'])
def download():
    try:
        data = request.get_json()
        results = data.get('results', [])
        
        if not results and processing_state.get("result"):
            file_path = processing_state["result"].get("file_path")
            if file_path and os.path.exists(file_path):
                return send_file(
                    file_path,
                    as_attachment=True,
                    download_name='greendeks_sonuclar.xlsx',
                    mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
                )
        
        df = pd.DataFrame(results)
        output = BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Sonuçlar')
        output.seek(0)
        
        return send_file(
            output,
            as_attachment=True,
            download_name='greendeks_sonuclar.xlsx',
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
        )
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Threaded modda ve debug açık çalıştırıyoruz
    print("🚀 Sunucu başlatılıyor...", flush=True)
    
    # KRİTİK DEĞİŞİKLİK: use_reloader=False
    # Bu, dosya okurken sunucunun kendini resetlemesini engeller.
    app.run(debug=True, port=5000, host='0.0.0.0', threaded=True, use_reloader=False)