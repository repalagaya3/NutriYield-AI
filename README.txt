NUTRIYIELD AI - WEBSITE PROTOTYPE
=================================

WHAT THIS VERSION DOES
- Responsive dashboard
- Add and save groundnut batch records
- Assumption-based kernel output calculator
- Optional groundnut image upload
- Batch history and batch details
- Reports and summary analytics
- SQLite database created automatically

IMPORTANT RESEARCH NOTE
This is the first website prototype. Its output figures are calculated from
percentages entered by the user. It does NOT yet contain a trained machine
learning model or a CNN image classifier. Uploaded images are stored with
the batch but are not classified. Do not present the estimates as validated
AI predictions or real mill measurements.

REQUIREMENTS
- Windows 10/11
- Python 3.10 or newer
- Visual Studio Code

SETUP ON WINDOWS
1. Extract the ZIP file.
2. Open VS Code.
3. Select File > Open Folder and choose the NutriYield_AI_Website folder.
4. Open Terminal > New Terminal.
5. Create a virtual environment:

   py -m venv venv

6. Activate it:

   PowerShell:
   .\venv\Scripts\Activate.ps1

   If PowerShell blocks activation, run:
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\venv\Scripts\Activate.ps1

   Command Prompt:
   venv\Scripts\activate

7. Install dependencies:

   py -m pip install -r requirements.txt

8. Start the website:

   py app.py

9. Open this address in Chrome:

   http://127.0.0.1:5000

HOW TO TEST
1. Click "Add new batch".
2. Enter a batch name, for example: Demo Batch 001.
3. Enter input weight: 100 kg.
4. Keep the example assumptions or change them.
5. Optionally upload a JPG or PNG groundnut image.
6. Click "Calculate & save batch".
7. View the output breakdown.
8. Open Batch History and Reports.

DATABASE
The file nutriyield.db is created automatically in the project folder
when the application starts and a batch is saved.

STOP THE SERVER
In the VS Code terminal, press CTRL + C.

SHARING THE WEBSITE
The address http://127.0.0.1:5000 works on your own computer only.
For another person to view it, deploy the application to a hosting service.
Do not expose Flask's development server directly to the public internet.
Before deployment, change the secret key, use production settings, and
configure secure file uploads and database storage.

NEXT DEVELOPMENT PHASES
1. Prepare documented public and synthetic datasets.
2. Train and evaluate a yield prediction model.
3. Train a properly labelled kernel image classifier.
4. Integrate model inference into Flask.
5. Add SHAP explanations and calibrated prediction intervals.
6. Migrate SQLite to MySQL if required by the project specification.
