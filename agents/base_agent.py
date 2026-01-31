import re
import torch
from utils.shared import retrieve_context

class BaseAgent:
    def __init__(self, model, tokenizer, system_prompt, index, chunks, fallback_message):
        self.model = model
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.index = index
        self.chunks = chunks
        self.fallback_message = fallback_message

    def invoke(self, query: str) -> str:
        q = query.strip()
        if not q:
            return self.fallback_message

        # ---- Lightweight greetings ----
        greetings = {"hi", "hello", "hey"}
        thanks = {"thanks", "thank you"}
        if q.lower() in greetings:
            return "Hello! I can help with car insurance or medical questions."
        if q.lower() in thanks:
            return "You're welcome!"

        # ---- RAG retrieval ----
        context = retrieve_context(query, self.index, self.chunks)

        if not context or len(context.strip()) < 30:
            return self.fallback_message

        # ---- Prompt construction ----
        prompt = (
            f"{self.system_prompt}\n\n"
            f"Context:\n{context}\n\n"
            f"Question:\n{query}\n\n"
            f"Answer:\n"
        )

        # ---- Tokenize and generate ----
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=1024
        )

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.3,
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # remove MCP/system tokens
        decoded = re.sub(r"<\|.*?\|>", "", decoded).strip()
        answer = decoded.split("Answer:")[-1].strip()

        if not answer or len(answer) < 5:
            return self.fallback_message

        # ---- Limit sentences ----
        return self._limit_sentences(answer)

    def _limit_sentences(self, text: str, max_sentences: int = 5000) -> str:
        """
        Limit output to a maximum number of sentences, remove bullet points.
        """
        text = re.sub(r"[•\-–]\s*", "", text)  # remove bullets
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        limited = " ".join(sentences[:max_sentences])
        return limited
