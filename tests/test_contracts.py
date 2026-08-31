import unittest

from inference_fabric.contracts import (
    ArtifactRef,
    CapabilityEvidence,
    FabricRequest,
    InputPart,
    Scope,
)


class ContractTests(unittest.TestCase):
    def test_text_request_contract(self):
        request = FabricRequest(
            request_id="r1",
            model="qwen",
            input=(InputPart(type="text", text="hello"),),
            scope=Scope(project="fabric"),
        )
        self.assertEqual(request.to_dict()["scope"]["project"], "fabric")

    def test_empty_request_rejected(self):
        with self.assertRaises(ValueError):
            FabricRequest(request_id="r1", model="qwen", input=())

    def test_text_requires_text(self):
        with self.assertRaises(ValueError):
            InputPart(type="text")

    def test_artifact_requires_sha256_identity(self):
        with self.assertRaises(ValueError):
            ArtifactRef(
                artifact_id="abc",
                type="image",
                media_type="image/png",
                size_bytes=1,
            )

    def test_artifact_accepts_content_address(self):
        artifact = ArtifactRef(
            artifact_id="sha256:" + "a" * 64,
            type="image",
            media_type="image/png",
            size_bytes=10,
        )
        self.assertEqual(artifact.scope, "user")

    def test_evidence_confidence_is_bounded(self):
        with self.assertRaises(ValueError):
            CapabilityEvidence(kind="profile", source="x", confidence=1.1)


if __name__ == "__main__":
    unittest.main()
