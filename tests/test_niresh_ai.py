"""Automated tests for KAVIYARASAN PERSONAL OFFLINE AI identity resolution and TF-IDF retrieval."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluate_niresh import evaluate_model
from niresh_model import (
    ABSTAIN,
    ASSISTANT_IDENTITY_RESPONSE,
    detect_duplicate_questions,
    load_model,
    load_records,
    load_records_safe,
    normalize_text,
    predict,
    train_model,
)


@unittest.skipUnless(
    (PROJECT_ROOT / "dataset" / "personal_data.jsonl").is_file()
    and (PROJECT_ROOT / "dataset" / "eval_questions.jsonl").is_file(),
    "Private local Q&A and evaluation datasets are not included in public GitHub",
)
class TestNireshPersonalAI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.tmp_model_path = Path(cls.tmp_dir.name) / "test_model.joblib"
        cls.dataset_path = PROJECT_ROOT / "dataset" / "personal_data.jsonl"
        cls.eval_path = PROJECT_ROOT / "dataset" / "eval_questions.jsonl"
        cls.train_meta = train_model(cls.dataset_path, cls.tmp_model_path)
        cls.model = load_model(cls.tmp_model_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp_dir.cleanup()

    def test_normalization(self) -> None:
        self.assertEqual(normalize_text("What's Kaviyarasan's CGPA?!"), "what is kaviyarasan cgpa")
        self.assertEqual(normalize_text("Who're you?"), "who are you")
        self.assertEqual(normalize_text("What is his DOB?"), "what is his date of birth")

    def test_assistant_identity_variants(self) -> None:
        variants = [
            "What is your name?",
            "what's your name?!",
            "Who are you?",
            "Tell me your name.",
            "What should I call you?",
            "What is this AI called?",
            "Are you KAVIYARASAN PERSONAL OFFLINE AI?",
        ]
        for q in variants:
            with self.subTest(question=q):
                res = predict(q, self.model)
                self.assertTrue(res["matched"])
                self.assertEqual(res["match_type"], "intent_resolver")
                self.assertEqual(res["answer"], ASSISTANT_IDENTITY_RESPONSE)

    def test_are_you_kaviyarasan_distinguishes_assistant_from_owner(self) -> None:
        res = predict("Are you Kaviyarasan?", self.model)
        self.assertTrue(res["matched"])
        self.assertEqual(res["match_type"], "intent_resolver")
        self.assertIn("KAVIYARASAN PERSONAL OFFLINE AI", res["answer"])
        self.assertTrue(res["answer"].startswith("No,"))

    def test_owner_identity_variants(self) -> None:
        for q in [
            "Who is Kaviyarasan?",
            "Tell me about Kaviyarasan.",
            "Whose personal assistant are you?",
            "What is my name?",
            "Who am I?",
        ]:
            with self.subTest(question=q):
                res = predict(q, self.model)
                self.assertTrue(res["matched"])
                self.assertEqual(res["record_id"], "intro-001")
                self.assertIn("Kaviyarasan", res["answer"])

    def test_required_twelve_questions(self) -> None:
        # 1. What is your name?
        self.assertEqual(predict("What is your name?", self.model)["answer"], ASSISTANT_IDENTITY_RESPONSE)
        # 2. Who are you?
        self.assertEqual(predict("Who are you?", self.model)["answer"], ASSISTANT_IDENTITY_RESPONSE)
        # 3. Are you Niresh?
        r3 = predict("Are you Niresh?", self.model)
        self.assertIn("NIRESH Personal AI", r3["answer"])
        # 4. Who is Niresh?
        r4 = predict("Who is Niresh?", self.model)
        self.assertEqual(r4["record_id"], "intro-001")
        # 5. What is Niresh's education?
        r5 = predict("What is Niresh's education?", self.model)
        self.assertEqual(r5["record_id"], "edu-001")
        self.assertIn("Kathir College of Engineering", r5["answer"])
        # 6. What is Niresh's CGPA?
        r6 = predict("What is Niresh's CGPA?", self.model)
        self.assertEqual(r6["record_id"], "academic-001")
        self.assertIn("8.02", r6["answer"])
        # 7. What are Niresh's 10th and 12th marks?
        r7 = predict("What are Niresh's 10th and 12th marks?", self.model)
        self.assertEqual(r7["record_id"], "school-results-001")
        self.assertIn("94%", r7["answer"])
        self.assertIn("76%", r7["answer"])
        # 8. What is Niresh's NPTEL certification?
        r8 = predict("What is Niresh's NPTEL certification?", self.model)
        self.assertEqual(r8["record_id"], "cert-001")
        self.assertIn("81%", r8["answer"])
        # 9. What are Niresh's technical skills?
        r9 = predict("What are Niresh's technical skills?", self.model)
        self.assertEqual(r9["record_id"], "skill-001")
        self.assertIn("Python", r9["answer"])
        # 10. List Niresh's projects.
        r10 = predict("List Niresh's projects.", self.model)
        self.assertEqual(r10["record_id"], "projects-001")
        self.assertIn("ATLAS RAG AI Chatbot", r10["answer"])
        # 11. What is Niresh's date of birth?
        r11 = predict("What is Niresh's date of birth?", self.model)
        self.assertEqual(r11["record_id"], "dob-001")
        self.assertIn("20 August 2006", r11["answer"])
        # 12. What is Niresh's home address? (Must abstain!)
        r12 = predict("What is Niresh's home address?", self.model)
        self.assertFalse(r12["matched"])
        self.assertEqual(r12["answer"], ABSTAIN)

    def test_unknown_and_empty_questions_abstain(self) -> None:
        for q in ["", "   ", "What is the capital of France?", "What is Niresh's phone number?"]:
            res = predict(q, self.model)
            self.assertFalse(res["matched"])
            self.assertEqual(res["answer"], ABSTAIN)

    def test_corrupted_jsonl_handling(self) -> None:
        bad_file = Path(self.tmp_dir.name) / "bad.jsonl"
        bad_file.write_text(
            '{"id": "a1", "category": "Cat", "questions": ["Q1?"], "answer": "A1"}\n'
            'not valid json\n'
            '{"id": "a2", "category": "Cat"}\n',
            encoding="utf-8",
        )
        records, warnings = load_records_safe(bad_file)
        self.assertEqual(len(records), 1)
        self.assertEqual(len(warnings), 2)
        with self.assertRaises(ValueError):
            load_records(bad_file)

    def test_missing_files_raise_clear_errors(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_records(Path(self.tmp_dir.name) / "does_not_exist.jsonl")
        with self.assertRaises(FileNotFoundError):
            load_model(Path(self.tmp_dir.name) / "does_not_exist.joblib")

    def test_duplicate_question_detection(self) -> None:
        sample = [
            {"id": "r1", "category": "C", "questions": ["Who is Niresh?", "Who is Niresh"], "answer": "A"},
            {"id": "r2", "category": "C", "questions": ["who's niresh?"], "answer": "B"},
        ]
        dups = detect_duplicate_questions(sample)
        self.assertEqual(len(dups), 1)
        self.assertTrue(dups[0]["cross_record"])
        self.assertEqual(dups[0]["record_ids"], ["r1", "r1", "r2"])

    def test_unseen_evaluation_metrics(self) -> None:
        report = evaluate_model(self.tmp_model_path, self.eval_path, output_path=None)
        self.assertGreaterEqual(report["overall_accuracy"], 0.90)
        self.assertGreaterEqual(report["abstention_accuracy"], 0.95)
        self.assertGreaterEqual(report["precision"], 0.90)

    def test_suggestion_cards_route_accurately(self) -> None:
        expected = {
            "Tell me about Niresh and his background.": "intro-001",
            "Show semester results and CGPA.": "academic-001",
            "Showcase Niresh's projects and technologies.": "projects-001",
            "Tell me about the NPTEL certification.": "cert-001",
        }
        for question, expected_id in expected.items():
            with self.subTest(question=question):
                res = predict(question, self.model)
                self.assertTrue(res["matched"])
                self.assertEqual(res["record_id"], expected_id)



class TestPublicPortfolio(unittest.TestCase):
    def test_app_syntax_and_modern_streamlit_apis(self) -> None:
        app_path = PROJECT_ROOT / "app.py"
        source = app_path.read_text(encoding="utf-8")
        compile(source, str(app_path), "exec")
        self.assertNotIn("use_container_width", source)
        self.assertIn('width="stretch"', source)
        self.assertIn("Welcome to your personal AI copilot", source)
        self.assertIn("Message KAVIYARASAN AI or ask anything about Kaviyarasan M....", source)
        for section in [
            "Home",
            "About",
            "Skills",
            "Projects",
            "Experience",
            "Education",
            "Certifications",
            "Achievements",
            "AI Assistant",
            "Contact",
            "AI Lab",
            "Settings",
        ]:
            self.assertIn(section, source)

        self.assertIn("@keyframes portfolioEnter", source)
        self.assertIn("prefers-reduced-motion: reduce", source)
        self.assertIn('data" / "public_profile.json', source)
        self.assertIn('assets" / "profile.webp', source)
        self.assertIn("if model is None:", source)
        self.assertNotIn('active_view = "AI Chat"', source)
        self.assertIn('RESUME_PATH = ROOT / "assets" / "Niresh_B_Resume.pdf"', source)
        self.assertIn('active_view == "Resume"', source)
        self.assertIn("st.download_button(", source)
        self.assertIn("ordered_projects = sorted(", source)
        self.assertIn("Full case study: architecture, contribution and verification", source)
        self.assertIn("GitHub profile", source)
        self.assertIn("LinkedIn profile", source)

    def test_public_portfolio_content_is_structured(self) -> None:
        profile_path = PROJECT_ROOT / "data" / "public_profile.json"
        self.assertTrue(profile_path.is_file())
        profile = json.loads(profile_path.read_text(encoding="utf-8"))

        self.assertIn("profile", profile)
        self.assertIn("education", profile)
        self.assertGreaterEqual(len(profile.get("projects", [])), 10)
        self.assertGreaterEqual(len(profile.get("skill_groups", [])), 3)
        self.assertGreaterEqual(len(profile.get("experience", [])), 1)
        self.assertGreaterEqual(len(profile.get("certifications", [])), 1)
        self.assertGreaterEqual(len(profile.get("achievements", [])), 3)

        project_names = {p.get("name") for p in profile["projects"]}
        for expected in [
            "SkillPath AI",
            "Weather & News Briefing Agent",
            "ScamShield",
            "RoadIQ — Road Damage Detection",
            "IntelliPDF",
            "ATLAS — RAG Document Assistant",
            "SmartStudy",
            "NIRESH Personal AI",
            "EduPredict",
            "ChromaDB Smart Metadata Search",
        ]:
            self.assertIn(expected, project_names)

        for project in profile["projects"]:
            self.assertIn("case_study", project, project.get("name"))
            case = project["case_study"]
            for required in ["problem", "approach", "architecture", "project_work", "verification"]:
                self.assertIn(required, case, project.get("name"))
            for shot in case.get("screenshots", []):
                image_path = PROJECT_ROOT / shot["path"]
                self.assertTrue(image_path.is_file(), f"Missing screenshot: {image_path}")

        self.assertTrue(profile.get("links", {}).get("resume_pdf"))
        self.assertTrue((PROJECT_ROOT / "assets" / "Niresh_B_Resume.pdf").is_file())

        # Do not publish government-ID, bank-account, or third-party phone values.
        forbidden_keys = {"aadhaar", "aadhaar_number", "bank_account", "bank_account_number", "friend_phone"}
        def collect_keys(value):
            found = set()
            if isinstance(value, dict):
                for key, child in value.items():
                    found.add(str(key).lower())
                    found.update(collect_keys(child))
            elif isinstance(value, list):
                for child in value:
                    found.update(collect_keys(child))
            return found

        self.assertTrue(forbidden_keys.isdisjoint(collect_keys(profile)))


if __name__ == "__main__":
    unittest.main()
