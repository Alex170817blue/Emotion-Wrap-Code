
import os
import tempfile
import zipfile

import unittest

from zip_inspector import ZipInspector


class TestZipInspector(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.inspector = ZipInspector()

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_zip(self, files):
        """
        files: dizionario {nome_file: contenuto}
        """
        zip_path = os.path.join(
            self.temp_dir.name,
            "test_export.zip"
        )

        with zipfile.ZipFile(zip_path, "w") as archive:
            for filename, content in files.items():
                archive.writestr(filename, content)

        return zip_path

    def test_valid_whatsapp_export(self):
        zip_path = self.create_zip({
            "chat.txt": "Test chat",
            "IMG-20261201-WA0001.jpg": b"fake image",
            "STK-20261201-WA0002.webp": b"fake sticker",
            "PTT-20261201-WA0003.opus": b"fake audio",
            "VID-20261201-WA0004.mp4": b"fake video",
        })

        result = self.inspector.inspect(zip_path)

        self.assertTrue(result.valid)
        self.assertEqual(len(result.chat_files), 1)
        self.assertEqual(result.total_media, 4)

        media_types = {
            media.media_type for media in result.media_files
        }

        self.assertEqual(
            media_types,
            {"image", "sticker", "audio", "video"}
        )

    def test_missing_txt_file(self):
        zip_path = self.create_zip({
            "IMG-20261201-WA0001.jpg": b"fake image",
        })

        result = self.inspector.inspect(zip_path)

        self.assertFalse(result.valid)
        self.assertTrue(
            any("TXT" in error for error in result.errors)
        )

    def test_multiple_txt_files(self):
        zip_path = self.create_zip({
            "chat1.txt": "First chat",
            "chat2.txt": "Second chat",
        })

        result = self.inspector.inspect(zip_path)

        self.assertTrue(result.valid)
        self.assertEqual(len(result.chat_files), 2)
        self.assertTrue(result.warnings)

    def test_unknown_file(self):
        zip_path = self.create_zip({
            "chat.txt": "Test chat",
            "document.pdf": b"fake pdf",
        })

        result = self.inspector.inspect(zip_path)

        self.assertTrue(result.valid)
        self.assertIn(
            "document.pdf",
            result.unknown_files
        )

    def test_path_traversal(self):
        zip_path = self.create_zip({
            "chat.txt": "Test chat",
            "../outside.txt": "malicious content",
        })

        result = self.inspector.inspect(zip_path)

        self.assertFalse(result.valid)
        self.assertTrue(
            any(
                "pericoloso" in error
                for error in result.errors
            )
        )

    def test_max_files_limit(self):
        zip_path = self.create_zip({
            "chat.txt": "Test chat",
            "image1.jpg": b"image",
            "image2.jpg": b"image",
        })

        inspector = ZipInspector(max_files=2)
        result = inspector.inspect(zip_path)

        self.assertFalse(result.valid)
        self.assertTrue(result.errors)

    def test_max_total_size_limit(self):
        zip_path = self.create_zip({
            "chat.txt": "Test chat",
            "image.jpg": b"x" * 100,
        })

        inspector = ZipInspector(max_total_size=50)
        result = inspector.inspect(zip_path)

        self.assertFalse(result.valid)

    def test_max_file_size_limit(self):
        zip_path = self.create_zip({
            "chat.txt": "Test chat",
            "image.jpg": b"x" * 100,
        })

        inspector = ZipInspector(max_file_size=50)
        result = inspector.inspect(zip_path)

        self.assertFalse(result.valid)

    def test_invalid_zip(self):
        invalid_path = os.path.join(
            self.temp_dir.name,
            "invalid.zip"
        )

        with open(invalid_path, "w") as file:
            file.write("This is not a ZIP")

        result = self.inspector.inspect(invalid_path)

        self.assertFalse(result.valid)
        self.assertTrue(result.errors)

    def test_missing_zip(self):
        result = self.inspector.inspect(
            os.path.join(self.temp_dir.name, "missing.zip")
        )

        self.assertFalse(result.valid)
        self.assertTrue(result.errors)


if __name__ == "__main__":
    unittest.main(verbosity=2)
