[← Collection](../README.md#collection) · [Full index](catalog.csv)

# Datasets and benchmarks

Use the source archives to build training sets and the benchmarks to compare forecasts, climate projections and language models. **Data** links lead to archives or access instructions. **Code** links lead to implementations. A dash means no separate resource is listed.

[Reanalysis](#reanalysis-and-climate-simulations) · [Forecasts](#weather-and-ocean-forecasts) · [Stations](#weather-stations) · [Precipitation](#precipitation-and-nowcasting) · [Extremes](#extreme-events-and-land-surface) · [Climate](#climate-projections-and-emulation) · [Language](#text-and-multimodal-benchmarks)

## Reanalysis and climate simulations

| Dataset | Paper or documentation | Venue | Resources |
|:---|:---|:---|:---|
| MORE | [MORE, a new convection-permitting reanalysis dataset over Italy and the Alpine region: validation and application in weather, climate and hydrology](https://essd.copernicus.org/articles/18/9223/2026/) | ESSD 2026 | [Data](https://doi.org/10.5281/zenodo.18470948) |
| Global air parcels | [A four-decade global Lagrangian air-parcel trajectory dataset for atmospheric moisture and heat analysis](https://essd.copernicus.org/articles/18/4593/2026/) | ESSD 2026 | [Data](https://doi.org/10.5281/zenodo.17952362) |
| DANRA | [DANRA: the kilometer-scale Danish regional atmospheric reanalysis](https://essd.copernicus.org/articles/18/2251/2026/) | ESSD 2026 | [Data](https://doi.org/10.5281/zenodo.17294179) |
| ERA5-Land | [ERA5-Land: a state-of-the-art global reanalysis dataset for land applications](https://essd.copernicus.org/articles/13/4349/2021/) | ESSD 2021 | [Data](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land) |
| ERA5 | [The ERA5 global reanalysis](https://doi.org/10.1002/qj.3803) | QJRMS 2020 | [Single levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) · [Pressure levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels) |
| MERRA-2 | [The Modern-Era Retrospective Analysis for Research and Applications, Version 2 (MERRA-2)](https://journals.ametsoc.org/view/journals/clim/30/14/jcli-d-16-0758.1.xml) | Journal of Climate 2017 | [Data](https://gmao.gsfc.nasa.gov/gmao-products/merra-2/data-access_merra-2/) |
| CMIP6 | [Overview of the Coupled Model Intercomparison Project Phase 6 (CMIP6) experimental design and organization](https://gmd.copernicus.org/articles/9/1937/2016/) | GMD 2016 | [Data](https://www.wcrp-cmip.org/cmip-data-access/) |
| SODA | [A Reanalysis of Ocean Climate Using Simple Ocean Data Assimilation (SODA)](https://journals.ametsoc.org/view/journals/mwre/136/8/2007mwr1978.1.xml) | Monthly Weather Review 2008 | [Data](https://www.soda.umd.edu/) |
| NMC and ECMWF analyses | [An Evaluation and Intercomparison of Global Analyses from the National Meteorological Center and the European Centre for Medium Range Weather Forecasts](https://journals.ametsoc.org/view/journals/bams/69/9/1520-0477_1988_069_1047_aeaiog_2_0_co_2.xml) | BAMS 1988 | — |

## Weather and ocean forecasts

[WeatherBench 2](https://sites.research.google/weatherbench/) defines the benchmark. WeatherBench-X is the evaluation framework and can also score forecasts against sparse station and satellite observations.

| Dataset | Paper or documentation | Venue | Resources |
|:---|:---|:---|:---|
| MAUSAM | [MAUSAM: An Observations-Focused Assessment of Global AI Weather Prediction Models During the South Asian Monsoon](https://doi.org/10.1029/2025MS005568) | JAMES 2026 | — |
| RealBench | [RealBench: Benchmarking Data-Driven Numerical Weather Forecasting Under Operational Conditions and Extreme Event Challenges](https://arxiv.org/abs/2605.24945) | arXiv 2026 | [Code](https://github.com/lixruize-del/NWP-Benchmark) |
| IndiaWeatherBench | [IndiaWeatherBench: A Dataset and Benchmark for Data-Driven Regional Weather Forecasting over India](https://arxiv.org/abs/2509.00653) | arXiv 2025 | [Data](https://huggingface.co/datasets/tungnd/IndiaWeatherBench) · [Code](https://github.com/tung-nd/IndiaWeatherBench) |
| WeatherBench-X | [WeatherBench-X documentation](https://weatherbench-x.readthedocs.io/en/latest/) | [Software release 2025](https://github.com/google-research/weatherbenchX/releases/tag/v2025.02.1) | [Code](https://github.com/google-research/weatherbenchX) |
| SeasonBench-EA | [SeasonBench-EA: A Multi-Source Benchmark for Seasonal Prediction and Numerical Model Post-Processing in East Asia](https://proceedings.neurips.cc/paper_files/paper/2025/hash/dabdd0930e28cbda8da623129f6971b8-Abstract-Datasets_and_Benchmarks_Track.html) | NeurIPS 2025 | [Data subset](https://doi.org/10.7910/DVN/EPEUGO) · [Code](https://github.com/SauryChen/SeasonBench-EA) |
| OceanBench | [OceanBench: A Benchmark for Data-Driven Global Ocean Forecasting systems](https://papers.neurips.cc/paper_files/paper/2025/hash/0d1635dfa43efe7477f9b6dab3168fd8-Abstract-Datasets_and_Benchmarks_Track.html) | NeurIPS 2025 | [Data](https://oceanbench.edito.eu/documentation/data-catalog/) · [Code](https://github.com/mercator-ocean/oceanbench) |
| ChaosBench | [ChaosBench: A Multi-Channel, Physics-Based Benchmark for Subseasonal-to-Seasonal Climate Prediction](https://papers.neurips.cc/paper_files/paper/2024/hash/4d3684dd7926754b48bc6cd99a840232-Abstract-Datasets_and_Benchmarks_Track.html) | NeurIPS 2024 | [Data](https://huggingface.co/datasets/LEAP/ChaosBench) · [Code](https://github.com/leap-stc/ChaosBench) |
| WeatherBench 2 | [WeatherBench 2: A Benchmark for the Next Generation of Data-Driven Global Weather Models](https://doi.org/10.1029/2023MS004019) | JAMES 2024 | [Data](https://weatherbench2.readthedocs.io/en/latest/data-guide.html) · [Code](https://github.com/google-research/weatherbench2) |
| SubseasonalClimateUSA | [SubseasonalClimateUSA: A Dataset for Subseasonal Forecasting and Benchmarking](https://proceedings.neurips.cc/paper_files/paper/2023/hash/18ef499ee57c4822e1e3ea9b9948af18-Abstract-Datasets_and_Benchmarks.html) | NeurIPS 2023 | [Data](https://github.com/microsoft/subseasonal_data/blob/main/DATA.md) · [Code](https://github.com/microsoft/subseasonal_data) |
| ClimateLearn | [ClimateLearn: Benchmarking Machine Learning for Weather and Climate Modeling](https://proceedings.neurips.cc/paper_files/paper/2023/hash/ed73c36e771881b232ef35fa3a1dec14-Abstract-Datasets_and_Benchmarks.html) | NeurIPS 2023 | [Code](https://github.com/aditya-grover/climate-learn) |
| WeatherBench Probability | [WeatherBench Probability: A benchmark dataset for probabilistic medium-range weather forecasting along with deep learning baseline models](https://arxiv.org/abs/2205.00865) | arXiv 2022 | [Data](https://github.com/pangeo-data/WeatherBench#download-the-data) |
| WeatherBench | [WeatherBench: A Benchmark Data Set for Data-Driven Weather Forecasting](https://doi.org/10.1029/2020MS002203) | JAMES 2020 | [Data](https://mediatum.ub.tum.de/1524895) · [Code](https://github.com/pangeo-data/WeatherBench) |

## Weather stations

| Dataset | Paper or documentation | Venue | Resources |
|:---|:---|:---|:---|
| M²Weather | [M²Weather: A Benchmark for Joint Multi-Station and Multi-Variable Weather Forecasting](https://arxiv.org/abs/2610.00370) | arXiv 2026 | [Data](https://huggingface.co/datasets/rongwen/M2-Weather) · [Code](https://github.com/hnu-vis/M2-Weather) |
| WIND-Bench | [WIND-Bench: A Benchmark Dataset for In-Situ Near-Surface Wind Speed Observations Across the Conterminous United States](https://arxiv.org/abs/2609.12228) | arXiv 2026 | — |
| WEATHER-5K | [Benchmarking Physics-Informed Time-Series Models for Operational Global Station Weather Forecasting](https://proceedings.mlr.press/v306/han26v.html) | ICML 2026 | [Data](https://github.com/taohan10200/WEATHER-5K#usage) · [Code](https://github.com/taohan10200/WEATHER-5K) |
| CIENS | [Operational convection-permitting COSMO/ICON ensemble predictions at observation sites (CIENS)](https://arxiv.org/abs/2508.03845) | arXiv 2025 | [Data](https://doi.org/10.35097/EOvvQEsgILoXpYTK) · [Code](https://github.com/slerch/CIENS) |
| PeakWeather | [PeakWeather: MeteoSwiss Weather Station Measurements for Spatiotemporal Deep Learning](https://arxiv.org/abs/2506.13652) | arXiv 2025 | [Data](https://huggingface.co/datasets/MeteoSwiss/PeakWeather) · [Code](https://github.com/MeteoSwiss/PeakWeather) |
| WeatherReal | [WeatherReal: A Benchmark Based on In-Situ Observations for Evaluating Weather Models](https://arxiv.org/abs/2409.09371) | arXiv 2024 | [Data](https://github.com/microsoft/WeatherReal-Benchmark/tree/main/Data) · [Code](https://github.com/microsoft/WeatherReal-Benchmark) |
| Weather2K | [Weather2K: A Multivariate Spatio-Temporal Benchmark Dataset for Meteorological Forecasting Based on Real-Time Observation Data from Ground Weather Stations](https://proceedings.mlr.press/v206/zhu23a.html) | AISTATS 2023 | [Data](https://huggingface.co/datasets/BUPT-PRIS-727/Weather2K) · [Code](https://github.com/Xun-Zhu/weather2k) |

## Precipitation and nowcasting

| Dataset | Paper or documentation | Venue | Resources |
|:---|:---|:---|:---|
| OpenSat4Weather | [The OpenSat4Weather dataset: Ku-band satellite link data for precipitation monitoring](https://essd.copernicus.org/articles/18/7455/2026/) | ESSD 2026 | [Data](https://doi.org/10.5281/zenodo.16530166) |
| RainAtlas | [RainAtlas: A Multi-Continental Dataset for Precipitation Downscaling](https://arxiv.org/abs/2609.39833) | arXiv 2026 | — |
| RainfallBench | [How Effective Are Time-Series Models for Precipitation Nowcasting? A Comprehensive Benchmark for GNSS-Based Precipitation Nowcasting](https://doi.org/10.1109/TGRS.2026.3671768) | IEEE TGRS 2026 | [Data](https://github.com/yfangZhang/RainfallBench/tree/main/dataset/gnss) · [Code](https://github.com/yfangZhang/RainfallBench) |
| RainShift | [Benchmarking the geographic generalization of deep learning models for precipitation downscaling](https://www.nature.com/articles/s41598-025-34557-4) | Scientific Reports 2026 | [Data](https://huggingface.co/datasets/RainShift/rainshift) |
| SatRain | [A Benchmark Dataset for Satellite-Based Estimation and Detection of Rain](https://www.nature.com/articles/s41597-026-06565-0) | Scientific Data 2026 | [Data](https://satrain.readthedocs.io/en/latest/intro.html) · [Code](https://github.com/ipwgml/satrain) |
| PostRainBench | [PostRainBench: A comprehensive benchmark and a new model for precipitation forecasting](https://www.climatechange.ai/papers/iclr2024/34) | ICLR workshop 2024 | [Data](https://github.com/yyyujintang/PostRainBench#dataset-1) · [Code](https://github.com/yyyujintang/PostRainBench) |
| KoMet | [Benchmark Dataset for Precipitation Forecasting by Post-Processing the Numerical Weather Prediction](https://arxiv.org/abs/2206.15241) | arXiv 2022 | [Data](https://github.com/osilab-kaist/KoMet-Benchmark-Dataset#-dataset-download) · [Code](https://github.com/osilab-kaist/KoMet-Benchmark-Dataset) |
| IowaRain | [IowaRain: A Statewide Rain Event Dataset Based on Weather Radars and Quantitative Precipitation Estimation](https://www.climatechange.ai/papers/icml2021/61) | ICML workshop 2021 | [Data](https://github.com/uihilab/IowaRain) |
| Rain-F | [Rain-F: A Fusion Dataset for Rainfall Prediction Using Convolutional Neural Network](https://doi.org/10.1109/IGARSS47720.2021.9555094) | IGARSS 2021 | — |
| RAIN-F+ | [RAIN-F+: The Data-Driven Precipitation Prediction Model for Integrated Weather Observations](https://www.mdpi.com/2072-4292/13/18/3627) | Remote Sensing 2021 | — |
| SEVIR | [SEVIR: A Storm Event Imagery Dataset for Deep Learning Applications in Radar and Satellite Meteorology](https://proceedings.neurips.cc/paper_files/paper/2020/hash/fa78a16157fed00d7a80515818432169-Abstract.html) | NeurIPS 2020 | [Data](https://registry.opendata.aws/sevir/) · [Code](https://github.com/MIT-AI-Accelerator/eie-sevir) |
| China, monthly | [1 km monthly temperature and precipitation dataset for China from 1901 to 2017](https://essd.copernicus.org/articles/11/1931/2019/) | ESSD 2019 | [Precipitation](https://doi.org/10.5281/zenodo.3114194) · [Temperature](https://doi.org/10.5281/zenodo.3185722) |
| Germany, hourly | [A gridded dataset of hourly precipitation in Germany: Its construction, climatology and application](https://elib.dlr.de/57270/) | Meteorologische Zeitschrift 2008 | — |

## Extreme events and land surface

| Dataset | Paper or documentation | Venue | Resources |
|:---|:---|:---|:---|
| Digital Typhoon V3 | [Digital Typhoon Dataset V3: Benchmarking for Multi-spectral Extension and Analyzing Systematic Bias in Intensity Regression](https://arxiv.org/abs/2610.21654) | arXiv 2026 | [Data](https://agora.ex.nii.ac.jp/digital-typhoon/dataset/V3/index.html.en) · [Code](https://github.com/kitamoto-lab/digital-typhoon) |
| Extreme Weather Bench | [Extreme Weather Bench: A framework and benchmark for evaluation of high-impact weather](https://arxiv.org/abs/2605.01126) | arXiv 2026 | [Code](https://github.com/brightbandtech/ExtremeWeatherBench) |
| TCBench | [TCBench: A Benchmark for Tropical Cyclone Track and Intensity Forecasting at the Global Scale](https://arxiv.org/abs/2601.23268) | arXiv 2026 | [Code](https://github.com/tcbench/TCBench) |
| DeepExtremeCubes | [DeepExtremeCubes: Earth system spatio-temporal data for assessing compound heatwave and drought impacts](https://www.nature.com/articles/s41597-025-04447-5) | Scientific Data 2025 | [Data](https://www.earthnet.tech/resources/datasets) |
| Digital Typhoon | [Digital Typhoon: Long-term Satellite Image Dataset for the Spatio-Temporal Modeling of Tropical Cyclones](https://papers.neurips.cc/paper_files/paper/2023/hash/7fc36bce5de315751001981baaf4751a-Abstract-Datasets_and_Benchmarks.html) | NeurIPS 2023 | [Data](https://agora.ex.nii.ac.jp/digital-typhoon/dataset/V1/index.html.en) · [Code](https://github.com/kitamoto-lab/digital-typhoon) |
| DroughtED | [DroughtED: A dataset and methodology for drought forecasting spanning multiple climate zones](https://www.climatechange.ai/papers/icml2021/22) | ICML workshop 2021 | [Data](https://www.kaggle.com/datasets/cdminix/us-drought-meteorological-data) |
| EarthNet2021 | [EarthNet2021: A Large-Scale Dataset and Challenge for Earth Surface Forecasting as a Guided Video Prediction Task](https://doi.org/10.1109/CVPRW53098.2021.00124) | CVPR EarthVision workshop 2021 | [Data](https://www.earthnet.tech/resources/datasets) · [Code](https://github.com/earthnet2021/earthnet-model-intercomparison-suite) |
| ClimateNet | [ClimateNet: an expert-labeled open dataset and deep learning architecture for enabling high-precision analyses of extreme weather](https://gmd.copernicus.org/articles/14/107/2021/) | GMD 2021 | [Data](https://portal.nersc.gov/project/ClimateNet/) · [Code](https://github.com/andregraubner/ClimateNet) |
| ExtremeWeather | [ExtremeWeather: A large-scale climate dataset for semi-supervised detection, localization, and understanding of extreme weather events](https://papers.neurips.cc/paper_files/paper/2017/hash/519c84155964659375821f7ca576f095-Abstract.html) | NeurIPS 2017 | [Data](https://extremeweatherdataset.github.io/) · [Code](https://github.com/eracah/hur-detect/tree/keras-tf) |

For post-disaster impact mapping, [BRIGHT](https://essd.copernicus.org/articles/17/6217/2025/) provides [satellite imagery and building damage labels](https://zenodo.org/records/14619797). Its [evaluation code](https://github.com/ChenHongruixuan/BRIGHT) measures damage assessment, a separate task from forecasting the weather event.

## Climate projections and emulation

| Dataset | Paper or documentation | Venue | Resources |
|:---|:---|:---|:---|
| ClimateBench v2.0 | [ClimateBench v2.0: Probabilistic Climate Model Benchmarking](https://arxiv.org/abs/2610.04558) | arXiv 2026 | [Code](https://github.com/climate-federation/ClimateBench2) |
| ISIMIP3 hourly | [A global hourly ISIMIP3 climate forcing dataset for impact modeling](https://essd.copernicus.org/articles/18/6637/2026/) | ESSD 2026 | [ISIMIP3a](https://doi.org/10.48364/ISIMIP.736682) · [ISIMIP3b](https://doi.org/10.48364/ISIMIP.170328) |
| Heat stress | [Global projections of heat stress at high temporal resolution using machine learning](https://essd.copernicus.org/articles/17/1153/2025/) | ESSD 2025 | [Data](https://doi.org/10.26050/WDCC/THI) |
| ClimSim | [ClimSim: A large multi-scale dataset for hybrid physics-ML climate emulation](https://proceedings.neurips.cc/paper/2023/hash/45fbcc01349292f5e059a0b8b02c8c3f-Abstract-Datasets_and_Benchmarks.html) | NeurIPS 2023 | [Data](https://huggingface.co/datasets/LEAP/ClimSim_high-res) · [Code](https://github.com/leap-stc/ClimSim) |
| ClimateSet | [ClimateSet: A Large-Scale Climate Model Dataset for Machine Learning](https://papers.neurips.cc/paper_files/paper/2023/hash/44a6769fe6c695f8dfb347c649f7c9f0-Abstract-Datasets_and_Benchmarks.html) | NeurIPS 2023 | [Data](https://huggingface.co/datasets/climateset/climateset) · [Code](https://github.com/RolnickLab/ClimateSet) |
| ClimateBench | [ClimateBench v1.0: A Benchmark for Data-Driven Climate Projections](https://doi.org/10.1029/2021MS002954) | JAMES 2022 | [Data](https://doi.org/10.5281/zenodo.5196512) · [Code](https://github.com/duncanwp/ClimateBench) |
| ClimART | [ClimART: A Benchmark Dataset for Emulating Atmospheric Radiative Transfer in Weather and Climate Models](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/f718499c1c8cef6730f9fd03c8125cab-Abstract-round2.html) | NeurIPS 2021 | [Data](https://github.com/RolnickLab/climart#getting-started) · [Code](https://github.com/RolnickLab/climart) |

## Text and multimodal benchmarks

| Dataset | Paper or documentation | Venue | Resources |
|:---|:---|:---|:---|
| OmniClimate-TC | [OmniClimate-TC: Physics-Aware Visual Abstractions for Multimodal Vision–Language Reasoning over Tropical Cyclones](https://doi.org/10.1145/3767308.3836120) | ACM Multimedia 2026 | — |
| SynopticBench | [SynopticBench: evaluating vision-language models on generating weather forecast discussions of the future](https://doi.org/10.1017/eds.2026.10050) | Environmental Data Science 2026 | [Data](https://huggingface.co/datasets/Aikyam-Lab/Synoptic-Bench) · [Code](https://github.com/timbhiggins/Synoptic-Bench) |
| MMClima | [MMClima: A Framework for Multimodal Climate Science Data and Evaluation](https://arxiv.org/abs/2606.10194) | arXiv 2026 | — |
| K-MetBench | [K-MetBench: A Multi-Dimensional Benchmark for Fine-Grained Evaluation of Expert Reasoning, Locality, and Multimodality in Meteorology](https://aclanthology.org/2026.findings-acl.275/) | Findings of ACL 2026 | [Data](https://huggingface.co/datasets/soyeonbot/K-MetBench) · [Code](https://github.com/kmetbench/kmetbench-release) |
| AtmosSci-Bench | [AtmosSci-Bench: Evaluating the Recent Advance of Large Language Model for Atmospheric Science](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d56d4d7442b88f035a02ebda68283f7f-Abstract-Datasets_and_Benchmarks_Track.html) | NeurIPS 2025 | [Data](https://github.com/Relaxed-System-Lab/AtmosSci-Bench#data-hosting) · [Code](https://github.com/Relaxed-System-Lab/AtmosSci-Bench) |
| CLLMate | [CLLMate: A Multimodal Benchmark for Weather and Climate Events Forecasting](https://aclanthology.org/2025.emnlp-main.886/) | EMNLP 2025 | [Data](https://github.com/hobolee/CLLMate/tree/main/data) · [Code](https://github.com/hobolee/CLLMate) |
| ClimateEval | [ClimateEval: A Comprehensive Benchmark for NLP Tasks Related to Climate Change](https://aclanthology.org/2025.climatenlp-1.13/) | ClimateNLP workshop 2025 | [Code](https://github.com/NLP-RISE/ClimateEval) |
| WXImpactBench | [WXImpactBench: A Disruptive Weather Impact Understanding Benchmark for Evaluating Large Language Models](https://aclanthology.org/2025.findings-acl.207/) | Findings of ACL 2025 | [Data](https://github.com/Michaelyya/WXImpactBench/tree/main/datasets) · [Code](https://github.com/Michaelyya/WXImpactBench) |
| ClimateBench-M | [ClimateBench-M: A Multi-Modal Climate Data Benchmark with a Simple Generative Method](https://arxiv.org/abs/2504.07394) | arXiv 2025 | [Series](https://huggingface.co/datasets/Violet24K/ClimateBench-M-TS) · [Images](https://huggingface.co/datasets/Violet24K/ClimateBench-M-IMG) · [Code](https://github.com/iDEA-iSAIL-Lab-UIUC/ClimateBench-M) |
| ClimaQA | [ClimaQA: An Automated Evaluation Framework for Climate Question Answering Models](https://proceedings.iclr.cc/paper_files/paper/2025/hash/3eff068e195daace49955348de9f8398-Abstract-Conference.html) | ICLR 2025 | [Data](https://huggingface.co/datasets/Rose-STL-Lab/ClimaQA) · [Code](https://github.com/Rose-STL-Lab/genie-climaqa) |
| ClimRetrieve | [ClimRetrieve: A Benchmarking Dataset for Information Retrieval from Corporate Climate Disclosures](https://aclanthology.org/2024.emnlp-main.969/) | EMNLP 2024 | [Data](https://github.com/tobischimanski/ClimRetrieve#expert-annotated-relevant-sources-dataset) · [Code](https://github.com/tobischimanski/ClimRetrieve) |
| ClimateBERT-NetZero | [ClimateBERT-NetZero: Detecting and Assessing Net Zero and Reduction Targets](https://aclanthology.org/2023.emnlp-main.975/) | EMNLP 2023 | [Data](https://huggingface.co/datasets/climatebert/netzero_reduction_data) |
| Climate social media | [Towards Fine-grained Classification of Climate Change related Social Media Text](https://aclanthology.org/2022.acl-srw.35/) | ACL Student Research Workshop 2022 | [Data](https://github.com/roopalv54/finegrained-climate-change-social-media) |
| NeuralNERE | [NeuralNERE: Neural Named Entity Relationship Extraction for End-to-End Climate Change Knowledge Graph Construction](https://www.climatechange.ai/papers/icml2021/76) | ICML workshop 2021 | — |
| CLIMATE-FEVER | [Climate-FEVER: A Dataset for Verification of Real-World Climate Claims](https://www.climatechange.ai/papers/neurips2020/67) | NeurIPS workshop 2020 | [Data](https://github.com/tdiggelm/climate-fever-dataset/tree/main/dataset) |
| ClimaText | [ClimaText: A Dataset for Climate Change Topic Detection](https://www.climatechange.ai/papers/neurips2020/69) | NeurIPS workshop 2020 | — |

[Back to the collection](../README.md#collection) · [Suggest a paper](../README.md#contributing)
