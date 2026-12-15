import { pipeline } from
  'https://cdn.jsdelivr.net/npm/@huggingface/transformers';

console.log("Loading Transformers.js...");

const chatbot = await pipeline(
    "text-generation",
    "onnx-community/Qwen2.5-0.5B-Instruct"
);

console.log("Just-Go GPT engine loaded!");