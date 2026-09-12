# Attribution and rights

The wavelet encoder-decoder and approximation-detail interaction build on the team's earlier WaveFHR-VNet work: Y. Lu et al., *Multi-scale, multi-basis wavelet voting network for automatic analysis of fetal heart rate signals*, IEEE Journal of Biomedical and Health Informatics, 2026. The shared model definitions preserve this lineage; the new release organization does not change authorship of inherited components.

Mean Teacher follows Tarvainen and Valpola, *Mean teachers are better role models*, NeurIPS 2017. Wavelet decomposition uses PyWavelets and the db4 basis. Neural components use PyTorch. Each dependency retains its own license.

The baseline entry points implement controlled 1-D adaptations of DyCON, BoCLIS, CGS, UGAC, DuCiSC, Semi-URF, DSAF and DVDF. They should be cited alongside MT-ProtoBalance when used. These adaptations are not endorsed by the original authors and do not replace the original implementations or benchmarks. Bibliographic entries are provided in [references.bib](docs/references.bib).

No blanket MIT/Apache or other redistribution license is newly assigned here. Original source and third-party rights remain in force. Where no license is specified, contact the relevant rights holder before reuse or redistribution. An open repository is not itself an unrestricted-use license.

The included architecture and aggregate-result figures are research presentation assets. No institutional patient traces or source clinical reports are included. Figure 1's illustrative FHR trace comes from the public LCU illustration used by the manuscript, not an institutional case release.
