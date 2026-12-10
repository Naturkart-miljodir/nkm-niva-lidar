# Marine Nature Mapping (Marint Naturkart): Drone-Based Green LiDAR 

_Please complete this README.md template according to the instructions._

This repository contains code for drone-based green LiDAR processing and habitat mapping in the marine nature mapping project "Marint Naturkart" (2025–2027).

The resulting drone-derived habitat maps are used as training data for satellite-based habitat mapping (see [github.com/naturkart-miljodir/nk-fieldgeo](https://github.com/Naturkart-miljodir/nk-fieldgeo)), enabling habitat mapping to be scaled up to the entire Norwegian coast.

The satellite-derived habitat map is then combined with other habitat distribution models (see [github.com/naturkart-miljodir/nkm-niva](https://github.com/Naturkart-miljodir/nkm-niva)) to classify marine nature types at the main type level according to [NiN 3.0](https://artsdatabanken.no/naturtyper/natur-i-norge/NIN-3.0-T-C-PE-NA-MB-NA-M).

## Requirements / Dependencies

_Document all requirements necessary to run the analysis and reproduce the results._

- **Hardware**:
  - **OS:** [Name, version/build]
  - **Memory (RAM):** [Total GB, speed]
  - **CPU:** [Model, total cores/threads]
  - **GPU:** [Model, VRAM, driver/CUDA]
  - **Storage:** [Type, size]
  - **Performance:** _Preferably specify expected runtime or benchmark tests for the analyses._
- **Execution environment:**
  - **Container:** _Dockerfile, Docker Compose, other relevant configuration files._
  - **Local PC:** _OS and version/build, important system dependencies (e.g. GDAL), and any other dependencies required by Python/R packages._
  - **Databricks:** _Databricks Runtime version, any cluster init scripts or policy requirements._
  - **Other execution environments:** _Describe relevant configurations and system requirements._
- **Software:**
  - [Software (version ≥ x.x)]
  - _Document all required software dependencies and versions (QGIS, ArcGIS Pro, eCognition, FME, etc.)._
- **AI tools:**
  - [AI tool (model + version ≥ x.x)]
  - _Document all AI tools and versions used (ChatGPT, Claude, etc.)_
  - _All relevant instruction files (e.g., `AGENTS.md` or `CLAUDE.md`) should be included in the repo._
  - _Briefly describe how the AI tools are used (e.g., documentation, analysis, code generation)._
- **Programming languages:**
  - [Programming language (version ≥ x.x)]
  - _Document all programming languages and versions used (Python, R, SQL, etc.)._
- **Analysis environment definition:**
  - _All required packages, dependencies, and versions must be specified in an environment file stored in the repository._
  - _The environment file must be sufficient to reproduce the analysis environment without manually installing or specifying packages and versions._
  - _`renv.lock` (\_recommended for R_), `pyproject.toml` (_recommended for Python_), `environment.yml`, `pixi.toml`, or `requirements.txt`.\_

  **R environment:**
  - _We recommend using `renv` to manage packages and dependencies._
  - _Any system dependencies required to build or run packages (e.g. GDAL, PROJ, and GEOS for geospatial packages) must be documented._
  - _If installing system dependencies requires specific commands, we recommend including a script (e.g. `.sh`) documenting the installation steps._
  - _R version must be >4.4._

  **Python environment:**
  - _We recommend using `uv` as the package manager and defining the environment in `pyproject.toml`._
  - _If conda support is needed, we recommend using `pixi`._
  - _See [uv-demo](https://github.com/miljodirektoratet/uv-demo) repository for recommended practices for Python development and reproducible environments._
  - _Python version must be >3.11._

  **ArcPy environment:**
  - _For analyses using ArcPy, we recommend using the Conda environment provided by ArcGIS Pro._
  - _The environment should be exported to an `environment.yml` file and stored in the repository._
  - _See [gis-utils-public](https://github.com/miljodirektoratet/gis-utils-public) for recommended practices for ArcPy development and reproducible environments._

## Structure

This repository follows a standard folder structure to make navigation easier.

- `/config` - Configuration files, parameter files.
- `/notebooks` - Python or Rmd notebooks.
- `/src`, `/R`, `/sql` - All code files.
- `/data` - Example data or small test files (if appropriate), as well as metadata.
- `/docs` - Methodology, reports, documentation.
- `/outputs` - Results (figures, tables, reports).

_The contractor may create other necessary files (such as `.gitignore`, etc.) as needed._

## Input / Output

- **Input**: _Describe which files are required, file formats, and example data. If data is retrieved from external sources, the version, extraction date, and procedure for retrieving the same data must be documented._
- **Output**: _Describe what the scripts generate, e.g. figures, tables, files, or reports._

### Data delivery

_Unless otherwise specified, data must be delivered through the Norwegian Environment Agency's data delivery portal ([Dataleveranser](https://dataleveranser.miljodirektoratet.no/sign_in/))._

- **Test data:** _Include a small test dataset (mock data) in the repository with the same format and structure as the actual input data, allowing the code to be tested directly._
- **Folder structure:** _Include the expected input and output folder structure in the repository, with test data placed in the appropriate locations. The actual data should be usable without modifying the code._

## Installation / Execution

- _Brief explanation of how to set up the environment and how and in which order the script(s) should be executed._

## License / Rights

See the [**LICENSE** file](LICENSE) for more information.
​‌
