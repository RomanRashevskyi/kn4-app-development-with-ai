import unittest

from app import schema


class SchemaTests(unittest.TestCase):
    def test_valid(self):
        d = schema.validate('{"answer": "14 днів [1]", "sources": [1, 1, 2], "found": true}')
        self.assertEqual(d, {"answer": "14 днів [1]", "sources": [1, 2], "found": True})

    def test_fenced_and_surrounded_json(self):
        self.assertTrue(schema.validate('```json\n{"answer":"a","sources":[],"found":false}\n```')["answer"])
        self.assertFalse(schema.validate('Ось відповідь: {"answer":"a","sources":[],"found":false} гарного дня')["found"])

    def test_rejects(self):
        bad = ["", "не json", "[1,2]", '{"answer":"a","sources":[]}',
               '{"answer":"","sources":[],"found":true}',
               '{"answer":"a","sources":[],"found":"так"}',
               '{"answer":"a","sources":"1","found":true}',
               '{"answer":"a","sources":["1"],"found":true}',
               '{"answer":"a","sources":[true],"found":true}',
               '{"answer":"a","sources":[1.5],"found":true}']
        for raw in bad:
            with self.assertRaises(schema.SchemaError, msg=raw):
                schema.validate(raw)

    def test_extra_fields_ignored(self):
        d = schema.validate('{"answer":"a","sources":[],"found":false,"думки":"..."}')
        self.assertEqual(set(d), {"answer", "sources", "found"})

    def test_schema_shape(self):
        s = schema.output_schema()
        self.assertEqual(set(s["required"]), {"answer", "sources", "found"})
        self.assertFalse(s["additionalProperties"])


if __name__ == "__main__":
    unittest.main()
