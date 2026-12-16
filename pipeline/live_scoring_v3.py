"""Opt-in Flask route, preserving the existing v2 dashboard and endpoints."""
from shared_scoring import score_text

def register_v3_scoring(app):
    from flask import request,jsonify
    @app.post('/api/v3/score')
    def score_v3():
        body=request.get_json(silent=True) if request.is_json else {'text':request.get_data(as_text=True)}
        text=body.get('text') if isinstance(body,dict) else None
        if not isinstance(text,str) or not text.strip() or len(text)>50000:
            return jsonify(error='Provide nonempty conversation text, at most 50000 characters'),400
        try: return jsonify(score_text(text))
        except ValueError as e: return jsonify(error=str(e)),400
