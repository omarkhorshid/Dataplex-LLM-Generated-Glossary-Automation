# LLM-Generated Glossary Automation

## Overview

This automation leverages Google's Generative AI (Gemini) to automatically generate business glossary terms and definitions for BigQuery tables and columns. The job analyzes table schemas, samples data, and uses AI to create human-readable business terminology and documentation, which is then stored in Google Cloud Dataplex's Business Glossary.

## Functionality

The job performs the following operations:

1. **Data Profiling**: Samples data from BigQuery tables to understand column content, data types, and value distributions

2. **AI-Powered Analysis**: Uses Gemini LLM to:
   - Generate business-friendly names for tables and columns
   - Create comprehensive definitions and descriptions
   - Identify business context and use cases
   - Suggest relevant business categories

3. **Glossary Population**: Creates or updates glossary terms in Dataplex Business Glossary with:
   - Business names and definitions
   - Data lineage links
   - Category classifications
   - Related term associations

4. **Metadata Linking**: Automatically links glossary terms to corresponding BigQuery tables and columns in Dataplex Catalog

## Prerequisites

- Google Cloud project with the following APIs enabled:
  - BigQuery API
  - Dataplex API
  - Vertex AI API (for Gemini)
- Service account with appropriate permissions:
  - BigQuery Data Viewer
  - Dataplex Glossary Editor
  - Dataplex Catalog Editor
  - Vertex AI User
- A Dataplex Business Glossary configured in your project

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `PROJECT_ID` | Yes | - | GCP project containing BigQuery data and Dataplex glossary |
| `REGION` | No | `europe-west1` | Region for Vertex AI and Dataplex resources |
| `GLOSSARY_ID` | Yes | - | Dataplex Business Glossary ID where terms will be created |
| `DATASET` | No | - | BigQuery dataset in format `project.dataset` (alternative to TABLE) |
| `TABLE` | No | - | Specific BigQuery table in format `project.dataset.table` |
| `START_INDEX` | No | `0` | Starting index for batch processing (useful for large datasets) |
| `GENAI_MODEL` | No | `gemini-3-pro-preview` | Gemini model version to use for generation |

## Deployment

Deploy this job to Google Cloud Run using the following command:

```bash
gcloud run jobs deploy generate-glossary-job \
    --source . \
    --region <your-region> \
    --project <your-project-id> \
    --tasks 1 \
    --task-timeout=604800s \
    --max-retries=0 \
    --set-env-vars PROJECT_ID=<your-project-id> \
    --set-env-vars REGION=<your-region> \
    --set-env-vars GLOSSARY_ID=<your-glossary-id> \
    --set-env-vars DATASET=<project-id>.<dataset-id> \
    --set-env-vars START_INDEX=0
```

### Example Deployment

```bash
gcloud run jobs deploy generate-glossary-job \
    --source . \
    --region us-central1 \
    --project my-data-platform \
    --tasks 1 \
    --task-timeout=604800s \
    --max-retries=0 \
    --set-env-vars PROJECT_ID=my-data-platform \
    --set-env-vars REGION=us-central1 \
    --set-env-vars GLOSSARY_ID=abc12345-e2604d89-89ff9b07-37ec6210 \
    --set-env-vars DATASET=my-data-platform.sales_data \
    --set-env-vars START_INDEX=0
```

## Execution

After deployment, execute the job:

```bash
gcloud run jobs execute generate-glossary-job \
    --region <your-region> \
    --project <your-project-id>
```

## Processing Options

You can process either an entire dataset or a specific table:

**Process entire dataset:**
```bash
--set-env-vars DATASET=<project-id>.<dataset-id>
```

**Process specific table:**
```bash
--set-env-vars TABLE=<project-id>.<dataset-id>.<table-id>
```

## Notes

- The task timeout is set to 604800 seconds (7 days) to accommodate large datasets
- GenAI API calls incur costs based on the number of tokens processed
- The `START_INDEX` parameter allows resuming processing from a specific point in case of interruptions
- Generated glossary terms can be reviewed and edited in the Dataplex Business Glossary UI
- The job uses Application Default Credentials from the Cloud Run service account for authentication
