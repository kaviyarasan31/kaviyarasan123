from pathlib import Path
from niresh_model import train_model

if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent
    dataset = project_dir / "dataset" / "personal_data.jsonl"
    model = project_dir / "models" / "niresh_personal_ai.joblib"

    print("=" * 64)
    print("KAVIYARASAN PERSONAL OFFLINE AI — TRAINING FROM YOUR OWN DATASET")
    print("No Qwen | No pretrained LLM | No paid API | CPU-based TF-IDF")
    print("=" * 64)

    result = train_model(dataset, model)

    print("\nTRAINING COMPLETE")
    print(f"Model name:              {result['model_name']}")
    print(f"Model type:              {result['model_type']}")
    print(f"Personal records:        {result['records']}")
    print(f"Question examples:       {result['question_examples']}")
    print(f"Held-out phrasing score: {result['heldout_question_accuracy']}")
    print(f"Saved model:             {result['model_file']}")
    print("Metadata:                models/training_metadata.json")
    print("\nNote: this is a text retrieval model, not a generative LLM.")
