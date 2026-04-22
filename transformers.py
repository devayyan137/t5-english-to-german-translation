from transformers import T5Tokenizer, T5ForConditionalGeneration
model_name = "t5-small"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)
text = "translate English to German: I am learning Artificial Intelligence and Machine Learning."
inputs = tokenizer(text, return_tensors="pt")
outputs = model.generate(**inputs, max_length=50)
translated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(translated_text)