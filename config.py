from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
MODEL_PATH = PROJECT_ROOT / "models" / "meta-llama" / "Llama-3.2-1B"

SERVERS = {
    "car": {
        "port": 8000,
        "tool": "car_insurance_chat", 
        "pdf": "data/policy.pdf"
    },
    "medical": {
        "port": 8001,
        "tool": "medical_chat",
        "pdf": "data/medical_guidelines.pdf"
    }
}
KEYWORDS = {
    "car": [
        "car", "vehicle", "auto", "motor",
        "insurance", "policy", "coverage", "premium", "deductible",
        "claim", "settlement", "reimbursement",
        "accident", "collision", "damage", "theft", "fire", "flood",
        "third party", "liability", "comprehensive",
        "own damage", "zero depreciation", "add-on",
        "renewal", "expiry", "lapse",
        "no claim bonus", "ncb",
        "garage", "service center", "cashless",
        "registration", "rc", "engine", "chassis"
    ],

    "medical": [
        "medical", "medicine", "health", "healthcare",
        "pain", "fever", "cough", "cold", "headache",
        "symptom", "diagnosis", "condition", "disease", "infection",
        "doctor", "physician", "hospital", "clinic", "emergency",
        "treatment", "therapy", "surgery", "procedure",
        "medicine", "tablet", "capsule", "injection", "dosage",
        "test", "blood test", "x-ray", "mri", "ct scan", "report",
        "guidelines", "protocol", "prevention", "vaccination"
    ]
}
