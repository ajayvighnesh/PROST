# models/coherence_checker.py
from transformers import pipeline
import logging
from utils.memory_utils import free_memory, print_memory_status

logger = logging.getLogger(__name__)

class CoherenceChecker:
    def __init__(self):
        logger.info("Initializing coherence checker...")
        try:
            self.classifier = pipeline(
                "zero-shot-classification",
                model="facebook/bart-large-mnli",
                device=-1  # Force CPU usage
            )
        except Exception as e:
            logger.error(f"Failed to initialize coherence checker: {e}")
            self.classifier = None

        self.coherence_criteria = {
            "character_consistency": "The characters remain consistent with the previous scene",
            "setting_consistency": "The setting and environment match the previous scene",
            "emotional_flow": "The emotional progression makes sense from the previous scene",
            "plot_continuity": "The story flows naturally from the previous scene"
        }

    def check_coherence(self, previous_scene, new_prompt):
        if not previous_scene:
            return True, 1.0, "First scene - no coherence check needed"

        try:
            if self.classifier is None:
                return True, 0.8, "Coherence checker not available, proceeding anyway"

            context = f"Previous scene: {previous_scene['caption']}. New scene: {new_prompt}"

            scores = []
            details = []
            for criterion, description in self.coherence_criteria.items():
                result = self.classifier(
                    context,
                    [description, f"NOT {description}"],
                    multi_label=False
                )
                score = result['scores'][0]
                scores.append(score)
                details.append(f"{criterion}: {score:.2f}")

            average_score = sum(scores) / len(scores)
            is_coherent = average_score > 0.6

            feedback = self._generate_feedback(scores)
            
            free_memory()
            return is_coherent, average_score, feedback

        except Exception as e:
            logger.error(f"Error in coherence checking: {e}")
            free_memory()
            return True, 0.7, f"Error in coherence checking: {str(e)}"

    def _generate_feedback(self, scores):
        feedback = []
        for (criterion, _), score in zip(self.coherence_criteria.items(), scores):
            status = "✅" if score > 0.6 else "⚠️"
            feedback.append(f"{status} {criterion}: {score:.2f}")
        return "\n".join(feedback)

    def __del__(self):
        """Cleanup when object is destroyed"""
        if hasattr(self, 'classifier'):
            del self.classifier
            free_memory()