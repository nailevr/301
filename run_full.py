#!/usr/bin/env python3
import os
from flask import Flask, send_from_directory
from inference import create_web_api

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Create API app
api_app = create_web_api()

# Wrap with a new app to also serve static files
app = api_app

@app.route('/')
def root():
	return send_from_directory(BASE_DIR, 'index.html')

@app.route('/<path:path>')
def static_proxy(path):
	# serve other files in project dir (script.js, styles.css)
	return send_from_directory(BASE_DIR, path)

if __name__ == '__main__':
	app.run(host='127.0.0.1', port=8000, debug=False)

