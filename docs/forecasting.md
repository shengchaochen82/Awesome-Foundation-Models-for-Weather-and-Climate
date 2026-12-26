[← Collection](../README.md#collection) · [Full index](catalog.csv)

# Forecasting, downscaling and generative models

Browse studies by the quantity they predict or the task they address. The final section collects methods from computer vision and scientific computing that underpin many of these models.

[Precipitation nowcasting](#precipitation-nowcasting) · [Regional weather and extreme events](#regional-weather-and-extreme-events) · [Downscaling and ensembles](#downscaling-and-ensembles) · [Satellite and solar forecasting](#satellite-and-solar-forecasting) · [Ocean and temperature prediction](#ocean-and-temperature-prediction) · [Generative climate modeling](#generative-climate-modeling) · [Foundational methods](#foundational-methods)

## Precipitation nowcasting

| Paper | Venue | Resources |
|:---|:---|:---|
| [Extreme Weather Nowcasting via Local Precipitation Pattern Prediction](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b16bff5d6e5e154adaf0b910277ae5b1-Abstract-Conference.html) (exPreCast) | ICLR 2026 | [Code](https://github.com/tony890048/exPreCast) |
| [FlowCast: Advancing Precipitation Nowcasting with Conditional Flow Matching](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fe112a9042ed19ec515ed700d394a8bb-Abstract-Conference.html) | ICLR 2026 | [Code](https://github.com/b-rbmp/FlowCast) |
| [Generative machine learning for skilful 3D radar nowcasting](https://www.nature.com/articles/s41612-026-01407-7) (EchoCast-3D) | npj Climate and Atmospheric Science 2026 | — |
| [IMALCast: Intensity-Aware Multimodal Alignment Learning for Heavy-Rainfall Nowcasting](https://arxiv.org/abs/2612.10714) | arXiv 2026 | — |
| [LangPrecip: Language-Aware Multimodal Precipitation Nowcasting](https://proceedings.mlr.press/v306/ling26a.html) | ICML 2026 | [Data](https://www.modelscope.cn/datasets/uussclear/LangPrecip-160K) |
| [Learning to Refine: Spectral-Decoupled Iterative Refinement Framework for Precipitation Nowcasting](https://proceedings.mlr.press/v306/zhou26bn.html) (SDIR) | ICML 2026 | [Code](https://github.com/RuntimeWarning/SDIR) |
| [MW-Nowcast: Six-hour ensemble nowcasting of extreme precipitation](https://arxiv.org/abs/2609.34836) | arXiv 2026 | — |
| [Physically-Guided Data-Space Rectified Flow for Precipitation Nowcasting](https://proceedings.mlr.press/v306/luo26l.html) | ICML 2026 | — |
| [Probabilistic Precipitation Nowcasting with Rectified Flow Transformers](https://openaccess.thecvf.com/content/CVPR2026/papers/Schusterbauer_Probabilistic_Precipitation_Nowcasting_with_Rectified_Flow_Transformers_CVPR_2026_paper.pdf) | CVPR 2026 | [Code](https://github.com/CompVis/weather-rf) |
| [StormDiT: A generative AI model bridges the 2–6 hour ‘gray zone’ in precipitation nowcasting](https://arxiv.org/abs/2601.20342) | arXiv 2026 | — |
| [AlphaPre: Amplitude-Phase Disentanglement Model for Precipitation Nowcasting](https://openaccess.thecvf.com/content/CVPR2025/papers/Lin_AlphaPre_Amplitude-Phase_Disentanglement_Model_for_Precipitation_Nowcasting_CVPR_2025_paper.pdf) | CVPR 2025 | [Code](https://github.com/linkenghong/AlphaPre) |
| [FuXi-Nowcast: Environment-conditioned deep learning for severe convection nowcasting](https://arxiv.org/abs/2512.08974) | arXiv 2025 | — |
| [Nowcast3D for effective precipitation nowcasting](https://arxiv.org/abs/2511.04659) | arXiv 2025 | [Code](https://github.com/Huaguan-Chen/Nowcast3D) |
| [Perceptually Constrained Precipitation Nowcasting Model](https://proceedings.mlr.press/v267/feng25h.html) (PercpCast) | ICML 2025 | [Code](https://github.com/fengwzh/PercpCast) |
| [CasCast: Skillful High-resolution Precipitation Nowcasting via Cascaded Modelling](https://proceedings.mlr.press/v235/gong24a.html) | ICML 2024 | [Code](https://github.com/OpenEarthLab/CasCast) |
| [Fourier Amplitude and Correlation Loss: Beyond Using L2 Loss for Skillful Precipitation Nowcasting](https://proceedings.neurips.cc/paper_files/paper/2024/hash/b54532b0e57eb963b19e00583376cda3-Abstract-Conference.html) (FACL) | NeurIPS 2024 | [Code](https://github.com/argenycw/FACL) |
| [Preformer: Simple and Efficient Design for Precipitation Nowcasting with Transformers](https://doi.org/10.1109/LGRS.2023.3325628) | IEEE GRSL 2024 | — |
| [SpatioTemporal Inference Network for Precipitation Nowcasting With Multimodal Fusion](https://doi.org/10.1109/JSTARS.2023.3321963) | IEEE JSTARS 2024 | — |
| [Transformer-Based Nowcasting of Radar Composites from Satellite Images for Severe Weather](https://doi.org/10.1175/AIES-D-23-0041.1) | AIES 2024 | — |
| [CLGAN: a generative adversarial network (GAN)-based video prediction model for precipitation nowcasting](https://gmd.copernicus.org/articles/16/2737/2023/) | Geoscientific Model Development 2023 | — |
| [DiffMet: Diffusion models and deep learning for precipitation nowcasting](https://hdl.handle.net/10852/103253) | Master’s thesis, University of Oslo 2023 | — |
| [Enhancing Spatial Variability Representation of Radar Nowcasting with Generative Adversarial Networks](https://www.mdpi.com/2072-4292/15/13/3306) | Remote Sensing 2023 | [Code](https://github.com/gaf6565/SVRE-Nowcasting) |
| [Latent diffusion models for generative precipitation nowcasting with accurate uncertainty quantification](https://arxiv.org/abs/2304.12891) (LDCast) | arXiv 2023 | [Code](https://github.com/MeteoSwiss/ldcast) |
| [PCT-CycleGAN: Paired Complementary Temporal Cycle-Consistent Adversarial Networks for Radar-Based Precipitation Nowcasting](https://doi.org/10.1145/3583780.3615006) | CIKM 2023 | — |
| [PreDiff: Precipitation Nowcasting with Latent Diffusion Models](https://proceedings.neurips.cc/paper_files/paper/2023/hash/f82ba6a6b981fbbecf5f2ee5de7db39c-Abstract-Conference.html) | NeurIPS 2023 | [Code](https://github.com/gaozhihan/PreDiff) |
| [Skilful nowcasting of extreme precipitation with NowcastNet](https://www.nature.com/articles/s41586-023-06184-4) | Nature 2023 | [Code and data](https://doi.org/10.24433/CO.0832447.v1) |
| [Skillful Radar-Based Heavy Rainfall Nowcasting Using Task-Segmented Generative Adversarial Network](https://ieeexplore.ieee.org/document/10182305) | IEEE TGRS 2023 | — |
| [TempEE: Temporal-Spatial Parallel Transformer for Radar Echo Extrapolation Beyond Auto-Regression](https://arxiv.org/abs/2304.14131) | arXiv 2023 | — |
| [Deep learning for twelve hour precipitation forecasts](https://www.nature.com/articles/s41467-022-32483-x) (MetNet-2) | Nature Communications 2022 | — |
| [Dynamic Multiscale Fusion Generative Adversarial Network for Radar Image Extrapolation](https://ieeexplore.ieee.org/document/9837952) | IEEE TGRS 2022 | — |
| [Experimental Study on Generative Adversarial Network for Precipitation Nowcasting](https://ieeexplore.ieee.org/document/9780397) | IEEE TGRS 2022 | — |
| [Motion-Guided Global–Local Aggregation Transformer Network for Precipitation Nowcasting](https://doi.org/10.1109/TGRS.2022.3217639) | IEEE TGRS 2022 | — |
| [Nowformer: A Locally Enhanced Temporal Learner for Precipitation Nowcasting](https://www.climatechange.ai/papers/neurips2022/80) | NeurIPS CCAI Workshop 2022 | — |
| [PredRANN: The spatiotemporal attention Convolution Recurrent Neural Network for precipitation nowcasting](https://doi.org/10.1016/j.knosys.2021.107900) | Knowledge-Based Systems 2022 | — |
| [Rainformer: Features Extraction Balanced Network for Radar-Based Precipitation Nowcasting](https://ieeexplore.ieee.org/document/9743916) | IEEE GRSL 2022 | [Code](https://github.com/Zjut-MultimediaPlus/Rainformer) |
| [Very Short-Term Rainfall Prediction Using Ground Radar Observations and Conditional Generative Adversarial Networks](https://doi.org/10.1109/TGRS.2021.3108812) | IEEE TGRS 2022 | — |
| [Broad-UNet: Multi-scale feature learning for nowcasting tasks](https://www.sciencedirect.com/science/article/pii/S089360802100349X) | Neural Networks 2021 | [Code](https://github.com/jesusgf96/Broad-UNet) |
| [PFST-LSTM: A SpatioTemporal LSTM Model With Pseudoflow Prediction for Precipitation Nowcasting](https://doi.org/10.1109/JSTARS.2020.3040648) | IEEE JSTARS 2021 | [Code](https://github.com/luochuyao/PFST-LSTM) |
| [PTCT: Patches with 3D-Temporal Convolutional Transformer Network for Precipitation Nowcasting](https://arxiv.org/abs/2112.01085) | arXiv 2021 | [Code](https://github.com/yangziao56/TCTN-pytorch) |
| [Skilful precipitation nowcasting using deep generative models of radar](https://www.nature.com/articles/s41586-021-03854-z) (DGMR) | Nature 2021 | [Code](https://github.com/openclimatefix/skillful_nowcasting) |
| [A Generative Adversarial Gated Recurrent Unit Model for Precipitation Nowcasting](https://doi.org/10.1109/LGRS.2019.2926776) | IEEE GRSL 2020 | [Code](https://github.com/LukaDoncic0/GAN-argcPredNet) |
| [MetNet: A Neural Weather Model for Precipitation Forecasting](https://arxiv.org/abs/2003.12140) | arXiv 2020 | [Code](https://github.com/openclimatefix/metnet) |
| [Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting](https://proceedings.neurips.cc/paper/2015/hash/07563a3fe3bbe7e3ba84431ad9d055af-Abstract.html) (ConvLSTM) | NeurIPS 2015 | [Code](https://github.com/ndrplz/ConvLSTM_pytorch) |

## Regional weather and extreme events

| Paper | Venue | Resources |
|:---|:---|:---|
| [A regional artificial intelligence model for skillful typhoon prediction](https://www.nature.com/articles/s44304-026-00219-2) (HITS) | npj Natural Hazards 2026 | [Code](https://github.com/ZeyiNiu/HITS) |
| [Accurate tropical cyclone intensity forecasts using a non-iterative spatiotemporal transformer model](https://www.nature.com/articles/s41612-025-01279-3) | npj Climate and Atmospheric Science 2026 | [Code](https://github.com/Alley0911/Tropical-Cyclone-Intensity-Forecasting-Network) |
| [Beyond isotropic uncertainty in tropical cyclone tracks with adaptive conformal prediction](https://www.nature.com/articles/s44304-026-00254-z) | npj Natural Hazards 2026 | [Code](https://doi.org/10.6084/m9.figshare.31742293) |
| [FuXi-TC: a generative framework integrating deep learning and physics-based models for improved tropical cyclone forecasts](https://www.nature.com/articles/s41612-026-01501-w) | npj Climate and Atmospheric Science 2026 | — |
| [Intelligent Shanghai Typhoon Model (ISTM): A Diffusion-Based Downscaling Emulator From AIFS to Kilometer-Scale Regional Reanalysis for Typhoon Forecasts](https://doi.org/10.1029/2025JH001072) | JGR: Machine Learning and Computation 2026 | — |
| [Learning Kilometer-Scale Weather Prediction with Global-Regional Alignment](https://arxiv.org/abs/2610.12401) | arXiv 2026 | — |
| [Regional Data-Driven Weather Modeling with a Global Stretched Grid](https://doi.org/10.1175/AIES-D-25-0001.1) | AIES 2026 | — |
| [Resolution-adaptive generative ensemble prediction with integrated global-to-regional modelling on unstructured meshes](https://www.nature.com/articles/s41612-026-01579-2) | npj Climate and Atmospheric Science 2026 | — |
| [Varda-single-1.0: deterministic data-driven weather forecasting at 1 km resolution over Switzerland’s complex topography](https://arxiv.org/abs/2610.01835) | arXiv 2026 | [Weights](https://huggingface.co/MeteoSwiss/Varda-single-1.0) |
| [A comparison of stretched-grid and limited-area modelling for data-driven regional weather forecasting](https://arxiv.org/abs/2507.18378) | arXiv 2025 | — |
| [A fast physics-based perturbation generator of machine learning weather model for efficient ensemble forecasts of tropical cyclone track](https://www.nature.com/articles/s41612-025-01009-9) | npj Climate and Atmospheric Science 2025 | — |
| [A regional high resolution AI weather model for the prediction of atmospheric rivers and extreme precipitation](https://www.nature.com/articles/s41612-025-01265-9) | npj Climate and Atmospheric Science 2025 | [Code](https://github.com/CW3E/regional-ai-6km) · [Data](https://doi.org/10.6075/J0H70G60) |
| [Building Machine Learning Limited Area Models: Kilometer-Scale Weather Forecasting in Realistic Settings](https://arxiv.org/abs/2504.09340) | arXiv 2025 | [Code](https://github.com/joeloskarsson/neural-lam-dev/releases/tag/building-ml-lams) |
| [Diffusion-LAM: Probabilistic Limited Area Weather Forecasting with Diffusion](https://www.climatechange.ai/papers/iclr2025/36) | ICLR CCAI Workshop 2025 | [Code](https://github.com/Erik-Wikingsson/neural-lam/tree/prob-model-boundary-ICLR-workshop-2025) |
| [TCP-Diffusion: A Multi-modal Diffusion Model for Global Tropical Cyclone Precipitation Forecasting with Change Awareness](https://proceedings.mlr.press/v267/huang25y.html) | ICML 2025 | [Code](https://github.com/Zjut-MultimediaPlus/TCP-Diffusion) |
| [A Novel Transformer Network With Shifted Window Cross-Attention for Spatiotemporal Weather Forecasting](https://doi.org/10.1109/JSTARS.2023.3323729) | IEEE JSTARS 2024 | — |
| [Comprehensive Transformer-Based Model Architecture for Real-World Storm Prediction](https://link.springer.com/chapter/10.1007/978-3-031-43430-3_4) | ECML PKDD 2023 | — |
| [Deep Learning for Day Forecasts from Sparse Observations](https://arxiv.org/abs/2306.06079) (MetNet-3) | arXiv 2023 | — |
| [DWFH: An improved data-driven deep weather forecasting hybrid model using Transductive Long Short Term Memory (T-LSTM)](https://doi.org/10.1016/j.eswa.2022.119270) | Expert Systems with Applications 2023 | — |
| [Comparison of BLSTM-Attention and BLSTM-Transformer Models for Wind Speed Prediction](https://doi.org/10.7546/CRABS.2022.01.10) | Comptes rendus de l’Académie bulgare des Sciences 2022 | — |
| [Developing Deep Learning Models for Storm Nowcasting](https://doi.org/10.1109/TGRS.2021.3110180) | IEEE TGRS 2022 | — |
| [Earthformer: Exploring Space-Time Transformers for Earth System Forecasting](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a2affd71d15e8fedffe18d0219f4837a-Abstract.html) | NeurIPS 2022 | [Code](https://github.com/amazon-science/earth-forecasting-transformer) |
| [MMSTN: A Multi-Modal Spatial-Temporal Network for Tropical Cyclone Short-Term Prediction](https://doi.org/10.1029/2021GL096898) | Geophysical Research Letters 2022 | — |
| [Time-series prediction of hourly atmospheric pressure using ANFIS and LSTM approaches](https://link.springer.com/article/10.1007/s00521-022-07275-5) | Neural Computing and Applications 2022 | — |
| [Numerical Weather Forecasting using Convolutional-LSTM with Attention and Context Matcher Mechanisms](https://arxiv.org/abs/2102.00696) | arXiv 2021 | [Code](https://github.com/sftekin/spatio-temporal-weather-forecasting) |
| [Spatiotemporal Swin-Transformer Network for Short Time Weather Forecasting](https://ceur-ws.org/Vol-3052/short19.pdf) | CIKM Workshops 2021 | — |
| [Towards physically consistent data-driven weather forecasting: Integrating data assimilation with equivariance-preserving deep spatial transformers](https://arxiv.org/abs/2103.09360) | arXiv 2021 | — |

## Downscaling and ensembles

| Paper | Venue | Resources |
|:---|:---|:---|
| [A super-resolution framework for downscaling machine learning weather prediction toward 1-km air temperature](https://www.nature.com/articles/s41612-026-01328-5) | npj Climate and Atmospheric Science 2026 | — |
| [DiffScale: Continuous Downscaling and Bias Correction of Subseasonal Wind Speed Forecasts Using Diffusion Models](https://doi.org/10.1029/2025MS005282) | JAMES 2026 | — |
| [Efficient Kilometer-Scale Precipitation Downscaling With Conditional Wavelet Diffusion](https://doi.org/10.1029/2025JH000941) | JGR: Machine Learning and Computation 2026 | — |
| [EnScale: Temporally-Consistent Multivariate Generative Downscaling via Proper Scoring Rules](https://doi.org/10.1029/2025MS005593) | JAMES 2026 | [Code](https://github.com/m-schillinger/enscale) |
| [Flow Matching for Convective-Scale Precipitation Downscaling](https://arxiv.org/abs/2606.00281) | arXiv 2026 | — |
| [HiResCastNet: A 3D Deep Learning Model for Probabilistic Regional High-Resolution Subseasonal Forecasting Through Downscaling](https://doi.org/10.1029/2026JH001400) | JGR: Machine Learning and Computation 2026 | — |
| [Machine Learning Emulation of Precipitation From km-Scale UK Regional Climate Simulations Using a Diffusion Model](https://doi.org/10.1029/2025MS005140) | JAMES 2026 | [Code](https://github.com/henryaddison/mlde/tree/v0.2.2) |
| [Universal Diffusion-Based Probabilistic Downscaling](https://arxiv.org/abs/2602.11893) | ICLR Workshop on AI and Partial Differential Equations 2026 | — |
| [WIND: Weather Inverse Diffusion for Zero-Shot Atmospheric Modeling](https://proceedings.mlr.press/v306/aich26a.html) | ICML 2026 | [Code](https://github.com/ml-jku/wind) |
| [A Generative Framework for Probabilistic, Spatiotemporally Coherent Downscaling of Climate Simulation](https://www.nature.com/articles/s41612-025-01157-y) | npj Climate and Atmospheric Science 2025 | [Code](https://github.com/schmidtjonathan/Climate2Weather) |
| [Fast, scale-adaptive and uncertainty-aware downscaling of Earth system model fields with generative machine learning](https://www.nature.com/articles/s42256-025-00980-5) | Nature Machine Intelligence 2025 | — |
| [Global spatio-temporal ERA5 precipitation downscaling to km and sub-hourly scale using generative AI](https://www.nature.com/articles/s41612-025-01103-y) | npj Climate and Atmospheric Science 2025 | — |
| [Residual corrective diffusion modeling for km-scale atmospheric downscaling](https://www.nature.com/articles/s43247-025-02042-5) (CorrDiff) | Communications Earth & Environment 2025 | [Code](https://github.com/NVIDIA/physicsnemo/tree/main/examples/weather/corrdiff) |
| [Generative emulation of weather forecast ensembles with diffusion models](https://doi.org/10.1126/sciadv.adk4489) (SEEDS) | Science Advances 2024 | — |
| [Precipitation Downscaling with Spatiotemporal Video Diffusion](https://proceedings.neurips.cc/paper_files/paper/2024/hash/669b0bb64ff9eff7a81a7858a54fe7a0-Abstract-Conference.html) (STVD) | NeurIPS 2024 | [Code](https://github.com/mandt-lab/STVD) |
| [Algorithmic Hallucinations of Near-Surface Winds: Statistical Downscaling with Generative Adversarial Networks to Convection-Permitting Scales](https://journals.ametsoc.org/view/journals/aies/2/4/AIES-D-23-0015.1.xml) | AIES 2023 | — |
| [SwinRDM: Integrate SwinRNN with Diffusion Model towards High-Resolution and High-Quality Weather Forecasting](https://ojs.aaai.org/index.php/AAAI/article/view/25105) | AAAI 2023 | — |
| [SwinVRNN: A Data-Driven Ensemble Forecasting Model via Learned Distribution Perturbation](https://doi.org/10.1029/2022MS003211) | JAMES 2023 | — |
| [A Generative Deep Learning Approach to Stochastic Downscaling of Precipitation Forecasts](https://doi.org/10.1029/2022MS003120) | JAMES 2022 | — |
| [Physically constrained generative adversarial networks for improving precipitation fields from Earth system models](https://www.nature.com/articles/s42256-022-00540-1) | Nature Machine Intelligence 2022 | — |
| [A generative adversarial network approach to (ensemble) weather prediction](https://www.sciencedirect.com/science/article/abs/pii/S0893608021000459) | Neural Networks 2021 | — |
| [Stochastic Super-Resolution for Downscaling Time-Evolving Atmospheric Fields With a Generative Adversarial Network](https://doi.org/10.1109/TGRS.2020.3032790) | IEEE TGRS 2021 | [Code](https://github.com/jleinonen/downscaling-rnn-gan) |

## Satellite and solar forecasting

| Paper | Venue | Resources |
|:---|:---|:---|
| [Integrating Weather Foundation Model and Satellite to Enable Fine-Grained Solar Irradiance Forecasting](https://arxiv.org/abs/2603.14845) (Baguan-solar) | arXiv 2026 | [Code](https://github.com/DAMO-DI-ML/Baguan-solar) |
| [Skillful Short-Term Forecasting of Clouds With a Cascade Diffusion Model](https://doi.org/10.1029/2025JH000976) | JGR: Machine Learning and Computation 2026 | [Code and data](https://zenodo.org/records/14643153) |
| [SolarCrossFormer: Improving Day-Ahead Solar Irradiance Forecasting by Integrating Satellite Imagery and Ground Sensors](https://doi.org/10.1109/TSTE.2025.3624044) | IEEE Transactions on Sustainable Energy 2026 | — |
| [Diffusion Models for High-Resolution Solar Forecasts](https://arxiv.org/abs/2302.00170) | arXiv 2023 | — |
| [Spatio-temporal interpretable neural network for solar irradiation prediction using transformer](https://www.sciencedirect.com/science/article/abs/pii/S0378778823006916) | Energy and Buildings 2023 | — |
| [MSTCGAN: Multiscale Time Conditional Generative Adversarial Network for Long-Term Satellite Image Sequence Prediction](https://ieeexplore.ieee.org/document/9791392) | IEEE TGRS 2022 | — |
| [NowCasting-Nets: Representation Learning to Mitigate Latency Gap of Satellite Precipitation Products Using Convolutional and Recurrent Neural Networks](https://ieeexplore.ieee.org/document/9732949) | IEEE TGRS 2022 | [Code](https://github.com/rehsani/NowCasting-nets) |
| [Understanding the Role of Weather Data for Earth Surface Forecasting Using a ConvLSTM-Based Model](https://openaccess.thecvf.com/content/CVPR2022W/EarthVision/papers/Diaconu_Understanding_the_Role_of_Weather_Data_for_Earth_Surface_Forecasting_CVPRW_2022_paper.pdf) | CVPR Workshops 2022 | [Code](https://github.com/dcodrut/weather2land) |
| [MCSIP Net: Multichannel Satellite Image Prediction via Deep Neural Network](https://doi.org/10.1109/TGRS.2019.2955538) | IEEE TGRS 2020 | — |
| [Towards Data-Driven Physics-Informed Global Precipitation Forecasting from Satellite Imagery](https://www.climatechange.ai/papers/neurips2020/70) | NeurIPS CCAI Workshop 2020 | — |

## Ocean and temperature prediction

| Paper | Venue | Resources |
|:---|:---|:---|
| [A Space-Time Partial Differential Equation Based Physics-Guided Neural Network for Sea Surface Temperature Prediction](https://www.mdpi.com/2072-4292/15/14/3498) | Remote Sensing 2023 | — |
| [Oceanfourcast: Emulating Ocean Models with Transformers for Adjoint-based Data Assimilation](https://meetingorganizer.copernicus.org/EGU23/EGU23-10810.html) | EGU General Assembly 2023 | — |
| [Physical Knowledge-Enhanced Deep Neural Network for Sea Surface Temperature Prediction](https://ieeexplore.ieee.org/document/10068549) | IEEE TGRS 2023 | — |
| [Physics-Guided Generative Adversarial Networks for Sea Subsurface Temperature Prediction](https://doi.org/10.1109/TNNLS.2021.3123968) | IEEE TNNLS 2023 | — |
| [Retracted · ILF-LSTM: enhanced loss function in LSTM to predict the sea surface temperature](https://link.springer.com/article/10.1007/s00500-022-06899-y) | Soft Computing 2022 | [Retraction notice](https://doi.org/10.1007/s00500-026-11212-2) |
| [Transformer for EI Niño-Southern Oscillation Prediction](https://doi.org/10.1109/LGRS.2021.3100485) | IEEE GRSL 2022 | — |
| [Physics-informed generative neural network: an application to troposphere temperature prediction](https://doi.org/10.1088/1748-9326/abfde9) | Environmental Research Letters 2021 | — |
| [TENT: Tensorized Encoder Transformer for Temperature Forecasting](https://arxiv.org/abs/2106.14742) | arXiv 2021 | [Code](https://github.com/onurbil/TENT) |

## Generative climate modeling

| Paper | Venue | Resources |
|:---|:---|:---|
| [Generating Physically-Consistent Satellite Imagery for Climate Visualizations](https://doi.org/10.1109/TGRS.2024.3493763) | IEEE TGRS 2024 | [Code](https://github.com/blutjens/eie-earth-public) |
| [TemperatureGAN: generative modeling of regional atmospheric temperatures](https://doi.org/10.1017/eds.2024.21) | Environmental Data Science 2024 | — |
| [A Generative Adversarial Network for Climate Tipping Point Discovery (TIP-GAN)](https://arxiv.org/abs/2302.10274) | arXiv 2023 | — |
| [DYffusion: A Dynamics-informed Diffusion Model for Spatiotemporal Forecasting](https://proceedings.neurips.cc/paper_files/paper/2023/hash/8df90a1440ce782d1f5607b7a38f2531-Abstract.html) | NeurIPS 2023 | [Code](https://github.com/Rose-STL-Lab/dyffusion) |
| [SPATE-GAN: Improved Generative Modeling of Dynamic Spatio-Temporal Patterns with an Autoregressive Embedding Loss](https://ojs.aaai.org/index.php/AAAI/article/view/20375) | AAAI 2022 | [Code](https://github.com/konstantinklemmer/spate-gan) |
| [Generative modeling of spatio-temporal weather patterns with extreme event conditioning](https://arxiv.org/abs/2104.12469) | arXiv 2021 | — |
| [Producing realistic climate data with generative adversarial networks](https://npg.copernicus.org/articles/28/347/2021/) | Nonlinear Processes in Geophysics 2021 | [Code](https://github.com/Cam-B04/Producing-realistic-climate-data-with-GANs) |
| [Climate-StyleGAN: Modeling Turbulent Climate Dynamics Using Style-GAN](https://ai4earthscience.github.io/neurips-2020-workshop/papers/ai4earth_neurips_2020_53.pdf) | NeurIPS AI for Earth Science Workshop 2020 | — |
| [MPL-GAN: Toward Realistic Meteorological Predictive Learning Using Conditional GAN](https://ieeexplore.ieee.org/document/9094665) | IEEE Access 2020 | — |

## Foundational methods

| Paper | Venue | Resources |
|:---|:---|:---|
| [PDE-Refiner: Achieving Accurate Long Rollouts with Neural PDE Solvers](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d529b943af3dba734f8a7d49efcb6d09-Abstract-Conference.html) | NeurIPS 2023 | [Code](https://github.com/pdearena/pdearena) |
| [PredRNN: A Recurrent Neural Network for Spatiotemporal Predictive Learning](https://doi.org/10.1109/TPAMI.2022.3165153) | IEEE TPAMI 2023 | [Code](https://github.com/thuml/predrnn-pytorch) |
| [Real-time Inference and Extrapolation via a Diffusion-inspired Temporal Transformer Operator (DiTTO)](https://arxiv.org/abs/2307.09072) | arXiv 2023 | — |
| [SwinLSTM: Improving Spatiotemporal Prediction Accuracy Using Swin Transformer and LSTM](https://openaccess.thecvf.com/content/ICCV2023/html/Tang_SwinLSTM_Improving_Spatiotemporal_Prediction_Accuracy_using_Swin_Transformer_and_LSTM_ICCV_2023_paper.html) | ICCV 2023 | [Code](https://github.com/SongTang-x/SwinLSTM) |
| [Masked Autoencoders Are Scalable Vision Learners](https://openaccess.thecvf.com/content/CVPR2022/papers/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.pdf) (MAE) | CVPR 2022 | [Code](https://github.com/facebookresearch/mae) |
| [Masked Autoencoders As Spatiotemporal Learners](https://proceedings.neurips.cc/paper_files/paper/2022/hash/e97d1081481a4017df96b51be31001d3-Abstract-Conference.html) (MAE-ST) | NeurIPS 2022 | [Code](https://github.com/facebookresearch/mae_st) |
| [Partial Differential Equations](https://books.google.com/books?id=Ott1EAAAQBAJ) | American Mathematical Society 2022 | — |
| [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) (ViT) | ICLR 2021 | [Code](https://github.com/google-research/vision_transformer) |
| [MotionRNN: A Flexible Model for Video Prediction with Spacetime-Varying Motions](https://arxiv.org/abs/2103.02243) | CVPR 2021 | [Code](https://github.com/thuml/MotionRNN) |
| [Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows](https://openaccess.thecvf.com/content/ICCV2021/papers/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.pdf) | ICCV 2021 | [Code](https://github.com/microsoft/Swin-Transformer) |
| [Convolutional Tensor-Train LSTM for Spatio-Temporal Learning](https://proceedings.neurips.cc/paper/2020/hash/9e1a36515d6704d7eb7a30d783400e5d-Abstract.html) (Conv-TT-LSTM) | NeurIPS 2020 | [Code](https://github.com/NVlabs/conv-tt-lstm) |
| [Denoising Diffusion Probabilistic Models](https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html) (DDPM) | NeurIPS 2020 | [Code](https://github.com/hojonathanho/diffusion) |
| [Disentangling Physical Dynamics From Unknown Factors for Unsupervised Video Prediction](https://openaccess.thecvf.com/content_CVPR_2020/html/Le_Guen_Disentangling_Physical_Dynamics_From_Unknown_Factors_for_Unsupervised_Video_Prediction_CVPR_2020_paper.html) (PhyDNet) | CVPR 2020 | [Code](https://github.com/vincent-leguen/PhyDNet) |
| [Eidetic 3D LSTM: A Model for Video Prediction and Beyond](https://openreview.net/forum?id=B1lKS2AqtX) | ICLR 2019 | [Code](https://github.com/google/e3d_lstm) |
| [Large Scale GAN Training for High Fidelity Natural Image Synthesis](https://openreview.net/forum?id=B1xsqj09Fm) (BigGAN) | ICLR 2019 | [Code](https://github.com/ajbrock/BigGAN-PyTorch) |
| [Progressive Growing of GANs for Improved Quality, Stability, and Variation](https://openreview.net/forum?id=Hk99zCeAb) | ICLR 2018 | [Code](https://github.com/tkarras/progressive_growing_of_gans) |
| [Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks](https://arxiv.org/abs/1511.06434) (DCGAN) | ICLR 2016 | [Code](https://github.com/Newmu/dcgan_code) |

[Back to the collection](../README.md#collection) · [Suggest a paper](../README.md#contributing)
