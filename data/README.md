# Azure LLM inference traces

`AzureLLMInferenceTrace_code.csv` (8,819 requests) and `AzureLLMInferenceTrace_conv.csv` (19,366 requests) are unmodified
copies from [Azure/AzurePublicDataset](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md)
at commit `77ed9f0`, published by Microsoft under
[CC-BY 4.0](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE). Each row is a request to a production LLM
service: when it arrived, its prompt tokens and its generated tokens. Each file covers a little under one hour.

> Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, Ricardo Bianchini. "Splitwise:
> Efficient generative LLM inference using phase splitting", ISCA 2024.

SHA-256:

    54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6  AzureLLMInferenceTrace_code.csv
    2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8  AzureLLMInferenceTrace_conv.csv
