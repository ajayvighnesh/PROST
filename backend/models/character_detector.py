# models/character_detector.py

import spacy
from typing import List, Dict, Any, Tuple
import logging
from transformers import pipeline
import re
import json
from pathlib import Path

logger = logging.getLogger(__name__)

class CharacterDetector:
    def __init__(self):
        """Initialize the character detector with NLP models"""
        try:
            # Load SpaCy model for named entity recognition
            self.nlp = spacy.load("en_core_web_sm")

            # Load transformer model for additional character detection
            self.ner_pipeline = pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english")

            # Initialize character storage
            self.characters_file = Path("data/characters.json")
            self.characters_file.parent.mkdir(exist_ok=True)
            self.load_characters()

            logger.info("Character detector initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing character detector: {e}")
            raise

    def load_characters(self):
        """Load existing character data from file"""
        try:
            if self.characters_file.exists():
                with open(self.characters_file, 'r') as f:
                    self.character_data = json.load(f)
            else:
                self.character_data = {
                    'characters': {},
                    'relationships': {},
                    'story_context': {}
                }
        except Exception as e:
            logger.error(f"Error loading character data: {e}")
            self.character_data = {
                'characters': {},
                'relationships': {},
                'story_context': {}
            }

    def save_characters(self):
        """Save character data to file"""
        try:
            with open(self.characters_file, 'w') as f:
                json.dump(self.character_data, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving character data: {e}")

    def _clean_name(self, name: str) -> str:
        """Clean and normalize character names"""
        name = name.strip()
        name = re.sub(r'\s+', ' ', name)
        return name.title()

    def _is_valid_character(self, name: str) -> bool:
        """Validate if the detected entity is likely a character name"""
        if len(name.strip()) < 2:
            return False
        if name.lower() in {'the', 'a', 'an', 'this', 'that', 'these', 'those'}:
            return False
        if re.match(r'^[0-9\W]+$', name):
            return False
        return True

    def detect_characters(self, text: str) -> Dict[str, Any]:
        """
        Detect characters and determine if specs are needed
        Returns: {
            'new_characters': [...],
            'existing_characters': [...],
            'needs_specs': bool,
            'character_details': {...}
        }
        """
        try:
            # Process text with both NLP models
            doc = self.nlp(text)
            ner_results = self.ner_pipeline(text)

            # Collect character mentions
            characters = set()

            # SpaCy detection
            for ent in doc.ents:
                if ent.label_ in {"PERSON", "PER"}:
                    name = self._clean_name(ent.text)
                    if self._is_valid_character(name):
                        characters.add(name)

            # Transformer detection
            for result in ner_results:
                if result['entity'] in ['B-PER', 'I-PER']:
                    name = self._clean_name(result['word'])
                    if self._is_valid_character(name):
                        characters.add(name)

            # Categorize characters
            new_characters = []
            existing_characters = []
            character_details = {}

            for char in characters:
                if char in self.character_data['characters']:
                    existing_characters.append(char)
                    character_details[char] = self.character_data['characters'][char]
                else:
                    new_characters.append(char)
                    character_details[char] = {}

            # Update context for existing characters
            for char in existing_characters:
                self._update_character_context(char, text)

            return {
                'new_characters': new_characters,
                'existing_characters': existing_characters,
                'needs_specs': len(new_characters) > 0,
                'character_details': character_details
            }

        except Exception as e:
            logger.error(f"Error in character detection: {e}")
            return {
                'new_characters': [],
                'existing_characters': [],
                'needs_specs': False,
                'character_details': {}
            }

    def _update_character_context(self, character: str, text: str):
        """Update context information for a character"""
        if character not in self.character_data['story_context']:
            self.character_data['story_context'][character] = []

        self.character_data['story_context'][character].append({
            'text': text,
            'timestamp': datetime.now().isoformat()
        })
        self.save_characters()

    def add_character_specs(self, character_name: str, specs: Dict[str, Any]) -> bool:
        """
        Add or update character specifications
        specs should include: name, age, appearance, personality, background
        """
        try:
            clean_name = self._clean_name(character_name)

            # Update or create character entry
            self.character_data['characters'][clean_name] = {
                **specs,
                'last_updated': datetime.now().isoformat()
            }

            # Initialize relationship and context if new character
            if clean_name not in self.character_data['relationships']:
                self.character_data['relationships'][clean_name] = {}

            if clean_name not in self.character_data['story_context']:
                self.character_data['story_context'][clean_name] = []

            self.save_characters()
            return True
        except Exception as e:
            logger.error(f"Error adding character specs: {e}")
            return False

    def get_character_specs(self, character_name: str) -> Dict[str, Any]:
        """Retrieve character specifications"""
        clean_name = self._clean_name(character_name)
        return self.character_data['characters'].get(clean_name, {})

    def enhance_prompt_with_specs(self, prompt: str, characters: List[str]) -> str:
        """Enhance the prompt with character specifications"""
        enhanced_prompt = prompt

        for char in characters:
            if char in self.character_data['characters']:
                specs = self.character_data['characters'][char]
                spec_text = []

                if 'appearance' in specs:
                    spec_text.append(specs['appearance'])
                if 'age' in specs:
                    spec_text.append(f"{specs['age']} years old")
                if 'personality' in specs:
                    spec_text.append(specs['personality'])

                if spec_text:
                    enhanced_prompt = enhanced_prompt.replace(
                        char,
                        f"{char} ({', '.join(spec_text)})"
                    )

        return enhanced_prompt

    def get_character_relationships(self, character_name: str) -> Dict[str, str]:
        """Get relationships for a character"""
        clean_name = self._clean_name(character_name)
        return self.character_data['relationships'].get(clean_name, {})

    def add_character_relationship(self, char1: str, char2: str, relationship: str) -> bool:
        """Add or update relationship between characters"""
        try:
            clean_char1 = self._clean_name(char1)
            clean_char2 = self._clean_name(char2)

            if clean_char1 not in self.character_data['relationships']:
                self.character_data['relationships'][clean_char1] = {}

            if clean_char2 not in self.character_data['relationships']:
                self.character_data['relationships'][clean_char2] = {}

            self.character_data['relationships'][clean_char1][clean_char2] = relationship
            self.character_data['relationships'][clean_char2][clean_char1] = self._inverse_relationship(relationship)

            self.save_characters()
            return True
        except Exception as e:
            logger.error(f"Error adding character relationship: {e}")
            return False

    def _inverse_relationship(self, relationship: str) -> str:
        """Get the inverse of a relationship"""
        relationships = {
            'friend': 'friend',
            'parent': 'child',
            'child': 'parent',
            'sibling': 'sibling',
            'spouse': 'spouse',
            'enemy': 'enemy'
        }
        return relationships.get(relationship.lower(), relationship)

    def get_character_summary(self) -> Dict[str, Any]:
        """Get a summary of all characters and their relationships"""
        return {
            'characters': self.character_data['characters'],
            'relationships': self.character_data['relationships'],
            'context_count': {
                char: len(contexts)
                for char, contexts in self.character_data['story_context'].items()
            }
        }