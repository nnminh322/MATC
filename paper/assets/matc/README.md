# MATC calibration in a VLM trained with RLVR

The forward path shows three abbreviated answers to the same question. The bars pertain to the last answer only. The example is schematic. Its binary verifier illustrates group credit, omitting MRCL length penalties. Production runs use eight answers.

The red path shows a gradient of the policy loss. The verifier gives scalar rewards. Group normalization gives a fixed advantage per response. The second forward pass replaces visual features with spatial means at a fixed prefix. Its only role is to estimate token weights. Both gradient estimates use the real image. The diagram highlights two number spans. Actual weights are soft and depend on tokenization.

Both scores test the same ordinary optimizer proposal. They differ in how that proposal is evaluated. The gate retains Full Text with a qualifying visual ticket or Full Text alone. Trials and subsequent updates use ordinary GSPO. No text parameters are selected. The projector and DeepStack mergers stay frozen throughout.

## Files and provenance

- `overview.tex` generates the annotated vector figure. The paper loads [the figure and caption](../../figures/overview.tex) with `\input{figures/overview}` in `paper/main.tex`. The caption file includes [the vector PDF](../../figures/overview.pdf). The [PNG version](../../figures/overview.png) is used in the repository README and can be used in slides.
- block-view/lvlm-schematic.png is the original diagram from Surendra Pathak, [Efficient Inference of Large Vision Language Models, Fig. 1](https://arxiv.org/abs/2603.27960v1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The overview rotates the figure, clips its input and output labels, and adds new forward and backward paths. Text Encoder denotes the text input embedding path. The generic diagram omits the Qwen-specific DeepStack connections. Keep the attribution with the figure.
- prpo-source.pdf is the downloaded RLVR training figure from Qiming Li et al., [PRPO, Figure 2](https://arxiv.org/abs/2606.08708), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original file is method_0504.pdf from the [arXiv archive](https://arxiv.org/src/2606.08708). The TikZ figure uses a viewport on its geometry example. The question, answers, weights and MATC training loop are new. The PRPO-specific objective and perturbations are omitted. Keep the attribution with the figure.
- block-view/ and qwen-detail/ retain the earlier static figures.

Rebuild from this directory with Tectonic and Poppler.

    tectonic overview.tex
    mv overview.pdf ../../figures/overview.pdf
    pdftoppm -scale-to 3200 -singlefile -png ../../figures/overview.pdf ../../figures/overview
