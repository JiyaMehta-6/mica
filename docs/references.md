# References

External sources used across MICA. Experiment-specific references are repeated
or narrowed in each experiment's `References.md`. Links point to the canonical
public location; no paid or account-gated source is required.

## Model architecture

1. Howard, A. G. et al. (2017). *MobileNets: Efficient Convolutional Neural
   Networks for Mobile Vision Applications.* arXiv:1704.04861.
   <https://arxiv.org/abs/1704.04861>
2. Sandler, M. et al. (2018). *MobileNetV2: Inverted Residuals and Linear
   Bottlenecks.* CVPR. arXiv:1801.04381.
   <https://arxiv.org/abs/1801.04381>
3. Lin, J. et al. (2020). *MCUNet: Tiny Deep Learning on IoT Devices.*
   NeurIPS. arXiv:2007.10319. <https://arxiv.org/abs/2007.10319>
4. Iandola, F. N. et al. (2016). *SqueezeNet: AlexNet-level accuracy with 50x
   fewer parameters.* arXiv:1602.07360. <https://arxiv.org/abs/1602.07360>

## Quantisation and numerics

5. Jacob, B. et al. (2018). *Quantization and Training of Neural Networks for
   Efficient Integer-Arithmetic-Only Inference.* CVPR. arXiv:1712.05877.
   <https://arxiv.org/abs/1712.05877>
6. Krishnamoorthi, R. (2018). *Quantizing deep convolutional networks for
   efficient inference: A whitepaper.* arXiv:1806.08342.
   <https://arxiv.org/abs/1806.08342>
7. Nagel, M. et al. (2021). *A White Paper on Neural Network Quantization.*
   arXiv:2106.08295. <https://arxiv.org/abs/2106.08295>
8. IEEE 754-2019. *Standard for Floating-Point Arithmetic.*
   <https://standards.ieee.org/ieee/754/6210/>
9. Yates, R. (2008). *Fixed-Point Arithmetic: An Introduction.* Digital Signal
   Labs technical report. (Publicly available technical note.)

## Compression

10. Han, S., Mao, H., Dally, W. J. (2016). *Deep Compression: Compressing Deep
    Neural Networks with Pruning, Trained Quantization and Huffman Coding.*
    ICLR. arXiv:1510.00149. <https://arxiv.org/abs/1510.00149>
11. Han, S., Pool, J., Tran, J., Dally, W. J. (2015). *Learning both Weights and
    Connections for Efficient Neural Networks.* NeurIPS. arXiv:1506.02626.
    <https://arxiv.org/abs/1506.02626>
12. Hinton, G., Vinyals, O., Dean, J. (2015). *Distilling the Knowledge in a
    Neural Network.* arXiv:1503.02531. <https://arxiv.org/abs/1503.02531>
13. Frankle, J., Carbin, M. (2019). *The Lottery Ticket Hypothesis: Finding
    Sparse, Trainable Neural Networks.* ICLR. arXiv:1803.03635.
    <https://arxiv.org/abs/1803.03635>

## Kernels and embedded runtimes

14. Lai, L., Suda, N., Chandra, V. (2018). *CMSIS-NN: Efficient Neural Network
    Kernels for Arm Cortex-M CPUs.* arXiv:1801.06601.
    <https://arxiv.org/abs/1801.06601>
15. David, R. et al. (2021). *TensorFlow Lite Micro: Embedded Machine Learning
    for TinyML Systems.* MLSys. arXiv:2010.08678.
    <https://arxiv.org/abs/2010.08678>
16. Banbury, C. et al. (2021). *MLPerf Tiny Benchmark.* NeurIPS Datasets and
    Benchmarks. arXiv:2106.07597. <https://arxiv.org/abs/2106.07597>
17. Chellapilla, K., Puri, S., Simard, P. (2006). *High Performance
    Convolutional Neural Networks for Document Processing.* (im2col-style
    lowering; public workshop paper.)

## Signal processing and sensor fusion

18. Davis, S., Mermelstein, P. (1980). *Comparison of parametric representations
    for monosyllabic word recognition in continuously spoken sentences.* IEEE
    Transactions on Acoustics, Speech, and Signal Processing, 28(4).
    <https://doi.org/10.1109/TASSP.1980.1163420>
19. Welch, P. D. (1967). *The use of fast Fourier transform for the estimation
    of power spectra.* IEEE Transactions on Audio and Electroacoustics, 15(2).
    <https://doi.org/10.1109/TAU.1967.1161901>
20. Kalman, R. E. (1960). *A New Approach to Linear Filtering and Prediction
    Problems.* Journal of Basic Engineering, 82(1).
    <https://doi.org/10.1115/1.3662552>
21. Welch, G., Bishop, G. (2006). *An Introduction to the Kalman Filter.* UNC
    Chapel Hill technical report TR 95-041.
    <https://www.cs.unc.edu/~welch/media/pdf/kalman_intro.pdf>

## Testing, robustness and security

22. Myers, G. J., Sandler, C., Badgett, T. (2011). *The Art of Software
    Testing*, 3rd edition. Wiley. ISBN 978-0-470-49870-9.
23. Miller, B. P., Fredriksen, L., So, B. (1990). *An empirical study of the
    reliability of UNIX utilities.* Communications of the ACM, 33(12).
    <https://doi.org/10.1145/96267.96279>
24. NIST FIPS 180-4. *Secure Hash Standard (SHS).*
    <https://csrc.nist.gov/publications/detail/fips/180/4/final>
25. Krawczyk, H., Bellare, M., Canetti, R. (1997). *HMAC: Keyed-Hashing for
    Message Authentication.* RFC 2104. <https://www.rfc-editor.org/rfc/rfc2104>
26. NIST SP 800-193. *Platform Firmware Resiliency Guidelines.*
    <https://csrc.nist.gov/publications/detail/sp/800-193/final>
27. Kuppusamy, T. K. et al. (2016). *Uptane: Securing Software Updates for
    Automobiles.* ESCAR Europe. <https://uptane.org/>

## Tool and specification documentation

28. TensorFlow Lite Micro — <https://github.com/tensorflow/tflite-micro>
29. Arm CMSIS-NN — <https://github.com/ARM-software/CMSIS-NN>
30. Espressif ESP-NN — <https://github.com/espressif/esp-nn>
31. ONNX specification — <https://onnx.ai/onnx/>
32. ONNX Runtime — <https://onnxruntime.ai/>
33. Arm GNU Toolchain —
    <https://developer.arm.com/downloads/-/arm-gnu-toolchain-downloads>
34. PlatformIO — <https://docs.platformio.org/>
35. ESP-IDF — <https://docs.espressif.com/projects/esp-idf/en/latest/esp32s3/>
36. ISO/IEC 9899:2018. *Programming languages — C.*

## Books

37. Warden, P., Situnayake, D. (2019). *TinyML: Machine Learning with
    TensorFlow Lite on Arduino and Ultra-Low-Power Microcontrollers.* O'Reilly.
    ISBN 978-1-492-05104-3.
38. Oppenheim, A. V., Schafer, R. W. (2010). *Discrete-Time Signal Processing*,
    3rd edition. Pearson. ISBN 978-0-13-198842-2.
