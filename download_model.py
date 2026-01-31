from transformers import AutoTokenizer, AutoModelForCausalLM
import os
from dotenv import load_dotenv

model_name = "meta-llama/Llama-3.2-1B"
cache_dir = "./models"

load_dotenv()
hf_token = os.getenv("HF_TOKEN")

tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, token=hf_token)
model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=cache_dir, token=hf_token)

print("✅ Model downloaded locally in ./models")


