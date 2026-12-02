# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Image-based document redaction (Layer 1, multimodal).

Rasterizes PDFs/images, then runs two detection paths concurrently per page: the text
path (the PDF's own text layer or the remote PaddleOCR service, into the PII detector,
giving exact word boxes and character offsets) and the picture path (pictures found
without a model, each classified by Gemma 4 E2B for faces, signatures, stamps and
medical images, and redacted whole). Redactions are burned in irreversibly, with the
image action of each type (black box, blur or none), so no detected PII survives in
the stored or rendered artifact.
"""

__all__ = ["redact"]
