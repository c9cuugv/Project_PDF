import unittest
import os
import shutil
import tempfile
from Matching_PDF import InvoiceMatcher, PDFProcessor
import fitz

class TestInvoiceMatcher(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.pdf_path_1 = os.path.join(self.test_dir, "test1.pdf")
        self.pdf_path_2 = os.path.join(self.test_dir, "test2.pdf")

        # Create dummy PDFs
        self.create_pdf(self.pdf_path_1, "This is invoice number one. Apple.")
        self.create_pdf(self.pdf_path_2, "This is invoice number two. Banana.")

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def create_pdf(self, path, text):
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 50), text)
        doc.save(path)
        doc.close()

    def test_pdf_extraction(self):
        text = PDFProcessor.extract_text(self.pdf_path_1)
        self.assertIn("invoice number one", text)

    def test_preprocess(self):
        text = "This is Invoice #1!"
        processed = PDFProcessor.preprocess_text(text)
        # stopwords 'this', 'is' removed. 'invoice', '1' (digits removed?)
        # My regex was [\W\d] replace with space. So digits are removed.
        # "invoice" remains.
        self.assertEqual(processed.strip(), "invoice")

    def test_train_and_match(self):
        matcher = InvoiceMatcher()
        matcher.train(self.test_dir)

        self.assertTrue(matcher.is_trained)

        # Create a matching file
        match_pdf = os.path.join(self.test_dir, "match.pdf")
        self.create_pdf(match_pdf, "invoice number one apple")

        best_match, score = matcher.match(match_pdf)
        self.assertEqual(best_match, self.pdf_path_1)
        self.assertTrue(score > 0.9)

if __name__ == '__main__':
    unittest.main()
