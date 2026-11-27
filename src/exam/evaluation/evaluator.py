import torch
import numpy as np
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    GPT2LMHeadModel, 
    GPT2TokenizerFast
)
import evaluate

class StyleTransferEvaluator:
    def __init__(
        self,
        bias_classifier_name="valurank/distilroberta-bias",
        device=None,
        cache_dir=None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Style Classifier (External model to judge if bias was removed)
        self.bias_tokenizer = AutoTokenizer.from_pretrained(
            bias_classifier_name,
            cache_dir=cache_dir,
        )
        self.bias_model = AutoModelForSequenceClassification.from_pretrained(
            bias_classifier_name,
            cache_dir=cache_dir,
        ).to(self.device).eval()

        # 2. Content Preservation (BERTScore)
        self.bertscore = evaluate.load("bertscore", cache_dir=cache_dir)

        # 3. Fluency Scorer (GPT-2 Perplexity)
        self.ppl_tokenizer = GPT2TokenizerFast.from_pretrained("gpt2", cache_dir=cache_dir)
        self.ppl_model = GPT2LMHeadModel.from_pretrained(
            "gpt2",
            cache_dir=cache_dir,
        ).to(self.device).eval()

    @torch.no_grad()
    def compute_style_accuracy(self, generated_texts, target_neutral_label=0):
        """
        Measures the percentage of rewritten outputs classified as NEUTRAL.
        Note: Check `self.bias_model.config.id2label` to verify which index corresponds to neutral.
        """
        neutral_count = 0
        neutral_probs = []

        for text in generated_texts:
            inputs = self.bias_tokenizer(
                text, return_tensors="pt", truncation=True, max_length=256
            ).to(self.device)
            logits = self.bias_model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).squeeze()
            
            pred_label = torch.argmax(probs).item()
            if pred_label == target_neutral_label:
                neutral_count += 1
            neutral_probs.append(probs[target_neutral_label].item())

        accuracy = neutral_count / len(generated_texts)
        avg_confidence = float(np.mean(neutral_probs))
        return accuracy, avg_confidence

    def compute_content_preservation(self, source_texts, generated_texts):
        """
        Measures semantic similarity between original biased text and rewritten output.
        """
        results = self.bertscore.compute(
            predictions=generated_texts, 
            references=source_texts, 
            lang="en",
            device=self.device
        )
        return float(np.mean(results["f1"]))

    @torch.no_grad()
    def compute_fluency_perplexity(self, generated_texts):
        """
        Calculates average GPT-2 perplexity. Lower scores indicate more natural text.
        """
        perplexities = []
        for text in generated_texts:
            if not text.strip():
                continue
            encodings = self.ppl_tokenizer(text, return_tensors="pt").to(self.device)
            # Labels equal to input_ids computes standard causal cross-entropy loss
            outputs = self.ppl_model(**encodings, labels=encodings.input_ids)
            ppl = torch.exp(outputs.loss).item()
            perplexities.append(ppl)

        return float(np.mean(perplexities))

    def evaluate_all(self, source_texts, generated_texts):
        # Inspect label mapping on first run to ensure target_neutral_label is accurate
        id2label = self.bias_model.config.id2label
        neutral_idx = [k for k, v in id2label.items() if "neutral" in v.lower() or "non" in v.lower()]
        target_idx = neutral_idx[0] if neutral_idx else 0

        style_acc, style_conf = self.compute_style_accuracy(generated_texts, target_neutral_label=target_idx)
        content_f1 = self.compute_content_preservation(source_texts, generated_texts)
        perplexity = self.compute_fluency_perplexity(generated_texts)

        # Harmonic mean of Style Accuracy and Content Preservation (G-Score / Joint Score)
        joint_score = 2 * (style_acc * content_f1) / (style_acc + content_f1 + 1e-9)

        return {
            "style_transfer_accuracy": round(style_acc * 100, 2),
            "avg_neutral_confidence": round(style_conf, 4),
            "content_preservation_bertscore": round(content_f1 * 100, 2),
            "joint_harmonic_score": round(joint_score * 100, 2),
            "fluency_perplexity": round(perplexity, 2)
        }
