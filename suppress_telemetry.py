"""Suppress ChromaDB telemetry errors completely."""
import os
import sys
import warnings

# Set environment variables before any chromadb imports
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY_IMPL"] = "none"

# Suppress all warnings from chromadb
warnings.filterwarnings("ignore", category=UserWarning, module="chromadb")
warnings.filterwarnings("ignore", message=".*telemetry.*")

# Redirect stderr to suppress telemetry print statements
class SuppressTelemetry:
    def __init__(self):
        self.original_stderr = sys.stderr
        self.filtered_stderr = None

    def __enter__(self):
        class FilteredStderr:
            def __init__(self, original):
                self.original = original

            def write(self, text):
                # Filter out telemetry messages
                if 'telemetry' not in text.lower() and 'capture()' not in text:
                    self.original.write(text)

            def flush(self):
                self.original.flush()

        self.filtered_stderr = FilteredStderr(sys.stderr)
        sys.stderr = self.filtered_stderr
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stderr = self.original_stderr
