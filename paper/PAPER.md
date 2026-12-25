# Bias scaling and exposure normalization in frozen image classifiers

Tony Thomas Di Croce

## Abstract

A dim image can retain evidence that a trained classifier fails to use. We tested how much recognition a frozen convolutional network could recover by changing the balance between its image response and its learned biases. At 1/64 linear intensity, scaling the first convolution’s biases raised accuracy from 19.11% to 55.28% on synthetic shapes and from 15.07% to 58.41% on digitally dimmed CIFAR-10 photographs. Reciprocal gain on the encoded input gave nearly the same accuracy, as an analysis of Group Normalization helps explain.

In a post hoc comparison on the same images, we decoded each input to linear light, brightened images below a training-set mean and re-encoded them. This simple correction reached 93.17% on shapes and 63.40% on photographs at 1/64 intensity. A supervised channel controller reached 88.36% on shapes and did better at the two brighter exposures. Bias scaling reveals sensitivity to signal strength. Under uniform simulated dimming, much of the lost accuracy was recoverable before the image reached the classifier.

## 1   Introduction

At dusk, a driver may recognize an approaching car from a pair of headlights long after its paint color and the contours of its body have disappeared from view. A similar distinction arises when looking at a city skyline at night. Rows of illuminated windows can reveal the outline of a skyscraper and the spacing of its floors while giving little indication of the color or material of its facade. The same image can support a confident answer to one question and leave another unresolved.

When recognition fails, the image may have lost essential detail, or a classifier may have difficulty using the detail that remains. Both can happen together. We can test the second possibility by holding the recorded pixels fixed and changing how the classifier processes them. We can also ask how much a simple correction to those pixels achieves on its own.

We encountered this question while studying how the selection and ordering of training examples affect visual recognition. In an exploratory comparison (Experiment 8), a three-layer convolutional neural network (CNN) and a small residual network trained on the same mixture of examples both exceeded 98% accuracy in daylight. When we reduced the intensity of the same synthetic scenes to 1/64 of daylight, mean accuracy across three paired training seeds fell to 20.18% for the CNN and 95.99% for the residual network. The second network’s performance showed that the dim images still contained enough information for accurate recognition. How much of that information could the first network use without further training?

<!-- page -->

### The bias as a controllable input

The two networks differed in depth, downsampling and several other design choices. One difference suggested a particularly simple test. The first convolution of the CNN added a learned bias to each output channel. The corresponding convolution in the residual network had no bias.

A familiar way to represent a bias is as a learned weight connected to an input whose value is always 1.0. As an image dims, the response of a filter to the image can shrink while the contribution from this constant input stays fixed. What would happen if we let the input vary with the strength of the image response?

We froze the classifier and varied the multiplier on its first-layer biases. Any recovery would show that the trained filters could support better recognition. It would leave open whether the same recovery was possible by amplifying the input.

### Two ways to amplify an image

The distinction between two input comparisons matters. To isolate the role of the bias, we first multiplied the classifier’s input by the reciprocal of the bias multiplier. This gain acts on the encoded pixel values seen by the network. Section 2 derives the conditions under which the two interventions agree.

To compensate for the simulated exposure change, we later tried applying gain in the same linear space in which we dimmed the scenes. We estimated gain from image brightness, without knowing the exposure. A matched version used the encoded pixels instead. Figure 1 shows how much the choice of space mattered at the lowest intensity.

Section 5 traces the exploratory work. Sections 6–8 report the internally planned validation, including fitting 112 bias multipliers and testing their portability. Section 9 reports post hoc comparisons prompted by review of those results. They reuse the same test images.

![Accuracy as simulated intensity falls on shapes and CIFAR-10](manuscript/exposure.png)

*Figure 1. Top-1 accuracy at three intensities, averaged across classifiers. Asterisks mark the two post hoc mean-matching methods. Both can brighten an image but never darken it. The reference is a daylight rendering or the original photograph.*

<!-- page -->

## 2   Why a fixed bias can outweigh a dim image

### From a constant input to a controllable one

Consider a neuron with n inputs, a weight for each input and an activation function f. We can write its bias b as a weight attached to one more input, conventionally fixed at 1.0. What changes if that input depends on the image?

$$
h_{\mathrm{fixed}} = f\left(\sum_{i=1}^{n} w_i x_i + b \cdot 1.0\right) \qquad h_{\mathrm{controlled}} = f\left(\sum_{i=1}^{n} w_i x_i + b \cdot \alpha(x)\right)
$$

The stored weight b is the same in both expressions. A multiplier of one recovers the original neuron. A multiplier of zero removes its bias contribution. In a convolution, each output channel has its own bias, shared across spatial locations. We can therefore apply a single multiplier to an entire layer or choose a separate one for each channel.

### A hundredfold drop in illumination

Let x now denote the input to the first convolution, W its filters and b its vector of channel biases. Before normalization or activation, the layer computes

$$
y = Wx + b
$$

Suppose illumination falls by a factor of 100. With fixed exposure, linear unsaturated measurements and negligible noise, the input becomes 0.01x. The same layer now computes

$$
y_{\mathrm{dim}} = 0.01Wx + b
$$

The image contribution falls to one hundredth of its original magnitude. The bias stays fixed. For a nonzero bias and image response, **the ratio of their magnitudes increases a hundredfold**. An offset that made a small correction in daylight can dominate the response in darkness.

### When a detector falls silent

For a simple neuron followed immediately by a rectified linear unit (ReLU), negative inputs give zero output. Suppose the filter contributes 0.8 in daylight and its bias is −0.2. Dimming the image moves the response below zero. Scaling the bias by the same factor moves it back above zero.

$$
\mathrm{ReLU}(0.8-0.2)=0.6 \qquad \mathrm{ReLU}(0.008-0.2)=0 \qquad \mathrm{ReLU}(0.008-0.002)=0.006
$$

The adjusted neuron responds again. Its output is still one hundredth of the daylight value. Scaling the bias restores the balance between the two terms, without restoring the original brightness or any lost image detail.

Two features of our experiment complicate this example. We dim linear light before sRGB encoding and quantization, so a hundredfold drop in illumination need not produce a hundredfold drop in the CNN input. Our classifiers also normalize the convolutional response before applying ReLU. We therefore need to ask which parts of the bias survive normalization.

<!-- page -->

### What survives Group Normalization?

Group Normalization (GroupNorm) [1] divides the channels into groups. For each image, it computes a mean and variance over all channels and spatial positions within each group. Let u be the vector of N values in one group. Write P for the operation that subtracts the group mean from every entry.

$$
\mu(u)=\dfrac{1}{N}\sum_{i=1}^{N}u_i \qquad Pu=u-\mu(u)\mathbf{1} \qquad v(u)=\dfrac{1}{N}\Vert Pu\Vert_2^2
$$

GroupNorm divides the centered values by the stabilized standard deviation, then applies a learned scale γ and shift β per channel. The constant ε keeps the denominator positive. The scale acts elementwise on the normalized response.

$$
\mathrm{GN}_{\varepsilon}(u)=\gamma\odot\dfrac{Pu}{\sqrt{v(u)+\varepsilon}}+\beta
$$

Now let z = Wx denote the bias-free response restricted to this group, and repeat each channel bias across its spatial positions. Because centering is linear, a common scalar multiplier α gives

$$
P(z+\alpha b)=Pz+\alpha Pb
$$

If every channel in the group has the same bias, then Pb is zero and that bias has no effect. If two equally sized channels have biases of 0.3 and 0.1, their shared mean is 0.2. Their centered biases are therefore +0.1 and −0.1. These offsets persist as the image fades. They also enter the variance through the squared length of the centered response. Changing either channel can thus affect every normalized value in the group.

### When bias scaling is equivalent to input gain

For a positive scalar α, define q = W(x/α) + b. Linearity of the bias-free convolution gives Wx + αb = αq. The centered response scales by α and its variance scales by α². Substituting these two facts into the normalization step gives

$$
\dfrac{P(\alpha q)}{\sqrt{v(\alpha q)+\varepsilon}}=\dfrac{\alpha Pq}{\sqrt{\alpha^2 v(q)+\varepsilon}}=\dfrac{Pq}{\sqrt{v(q)+\varepsilon/\alpha^2}}
$$

Applying the same learned scale and shift on both sides yields the identity

$$
\mathrm{GN}_{\varepsilon}(Wx+\alpha b)=\mathrm{GN}_{\varepsilon/\alpha^2}\left(W(x/\alpha)+b\right)
$$

The identity requires positive α and unclipped input gain. With ε unchanged, reciprocal gain can give a different result, particularly when the group variance is small.

### An interpretation as automatic gain control

Let s be the root mean square of the bias-free first response after centering each group, pooled across all channels and locations. For positive s, the rule in Section 4.4 sets α = min(1, s/τ) with τ = 0.12. Its reciprocal gives an input gain computed from the original image. Since convolution without bias and group centering are linear, the response strength after unclipped amplification is

$$
G(s)=\dfrac{1}{\alpha}=\max\left(1,\dfrac{\tau}{s}\right) \qquad s'=G(s)s=\max(s,\tau).
$$

This is one-sided automatic gain control. A response of 0.024 receives a gain of five, while a response of 0.20 passes unchanged. The floor applies to the pooled measurement. Scaling the bias leaves the raw image response unchanged but adjusts its balance with the bias. Independent channel multipliers generally have no single equivalent input gain.

<!-- page -->

## 3   Related work

### Side information and the first convolution

Kang, Dhar and Chan [2] describe a constant image channel as an extra bias input in their CNN-X baseline. They replicate side information across the image and concatenate it with the visual input.

A channel of value t contributes t times the sum of its filter coefficients away from padded boundaries. If the sum is b, setting t = α − 1 gives the correction from b to αb. Scaling the intercept directly avoids boundary effects.

### Conditional filters and feature shifts

Dynamic Convolution [3] combines affine maps using input-dependent mixture weights. Consider two maps that share filters W and have biases zero and b. Mixing them with weights 1 − α and α gives our scalar intervention exactly.

$$
(1-\alpha)Wx+\alpha(Wx+b)=Wx+\alpha b
$$

FiLM [4] can implement the same operation per channel with unit scale and shift (α − 1)b before GroupNorm. LAConv [5] predicts a bias from pooled features for image fusion. Our multipliers can only attenuate a stored bias or leave it unchanged. Squeeze-and-Excitation [10] instead recalibrates feature responses, and BitFit [11] updates bias parameters in language models.

### Where and when adaptation occurs

De Vries et al. [7] condition normalization scales and shifts on language. Tent [13] updates channelwise affine parameters online by minimizing prediction entropy on test batches. Our controllers learn from labeled training scenes and run on one test image without optimization. A bias before GroupNorm can also change the variance used for other channels.

Mohan et al. [6] remove additive constants to control the scaling behavior of a denoiser. Saied and Fleuret [15] obtain normalization equivariance by normalizing the input and undoing that normalization on the output of an image-to-image model. Our classifier produces class scores. We test its accuracy after one-sided input gain without claiming exact equivariance.

### Illumination correction before recognition

ALCN [14] learns image-dependent parameters for local contrast normalization using recognition performance. Low-FaceNet [8] uses a frozen face recognizer to train an enhancement network. Our post hoc control uses one global gain estimated from a training-image mean. This choice directly tests a uniform exposure change and cannot correct different regions independently.

<!-- page -->

## 4   Experimental design

### 4.1   Separating object identity, view and exposure

A photograph taken at dusk may differ from a daytime photograph in pose, shadows and background as well as illumination. We rendered synthetic scenes so that we could change exposure while keeping the other properties of a view fixed. This isolates a change in the light reaching the simulated sensor. It also limits the conclusions we can draw about real scenes.

![Eight classes under three exposures](manuscript/scenes.png)

*Figure 2. The first development view of each class at full, 1/8 and 1/64 intensity. We enlarged the 32 × 32 RGB images without adjusting contrast.*

A **class** specifies a polygon template, such as a house. We perturbed its vertices and varied its width and height to create an **identity** with a fixed outline. A **view** places that identity at a particular position, orientation and scale, with a sampled texture and background. We assigned identities to splits before rendering, so every view of a given house stayed in the same split.

![Two house outlines and three rendered views of each](manuscript/identities.png)

*Figure 3. Each group shows one house in its reference pose as an outline, followed by three development views of that same identity. The class label is shared across both groups.*

*Table 1. Identity counts across the eight classes. The feedback split served the earlier curriculum study. The sealed split was used only for the final evaluation.*

| Split | Use in this study | Per class | All classes |
|---|---|---:|---:|
| Training | Classifier and controller fitting | 120 | 960 |
| Feedback | Unused | 30 | 240 |
| Development | Comparisons and diagnostics | 20 | 160 |
| Sealed | Held-out evaluation | 30 | 240 |

Each development condition contained eight views of each of 160 identities, giving 1,280 images. We sampled texture families independently of class. For each view we multiplied linear RGB by 1, 1/8 or 1/64 (0, −3 or −6 stops), encoded the result as eight-bit sRGB and divided by 255. We call the reference exposure daylight. Chance accuracy was 12.5%.

<!-- page -->

### 4.2   Classifier architecture and training

The synthetic classifier contained three convolutional stages. Each used stride one and one pixel of zero padding, followed by four-group GroupNorm (ε = 0.00001), ReLU and max pooling with stride two. During classifier training every bias multiplier was one.

![Convolution followed by a scaled bias, normalization, activation and pooling](manuscript/stage.png)

*Figure 4. One classifier stage. The multiplier changes the additive bias before GroupNorm. The normalization scale and shift remain fixed during controller fitting.*

*Table 2. Spatial dimensions are height × width × channels. The bias column counts convolutional and linear intercepts. The controller can scale the 112 convolutional intercepts only.*

| Operation | Output | Biases | Controlled |
|---|---|---:|---:|
| RGB input | 32 × 32 × 3 | — | — |
| Convolution 1 | 32 × 32 × 16 | 16 | 16 |
| Max pool 1 | 16 × 16 × 16 | — | — |
| Convolution 2 | 16 × 16 × 32 | 32 | 32 |
| Max pool 2 | 8 × 8 × 32 | — | — |
| Convolution 3 | 8 × 8 × 64 | 64 | 64 |
| Max pool 3 | 4 × 4 × 64 | — | — |
| Global average pool | 64 | — | — |
| Linear classifier | 8 | 8 | 0 |

We trained each synthetic classifier with cross-entropy for 500 AdamW updates of 32 images (learning rate 0.001, weight decay 0.01). The 16,000 presentations were split equally among ordinary views, exposure changes within two stops, partial shadows, conflicting textures and silhouettes. Ordinary views used a class-associated texture with probability 0.9. A conflicting view always carried a texture associated with another class.

### 4.3   Where the controller enters

![The first response feeds both the classifier and a separate bias controller](manuscript/paths.png)

*Figure 5. The 112-output controller. The first convolution runs once. Its response feeds both paths. Green boxes contain the learned controller. Its three branches supply one multiplier per channel to the bias additions in Figure 4.*

During controller fitting, classification errors propagate through the frozen classifier to the controller. The optimizer updates only the controller parameters. All 24,328 classifier parameters, including the stored biases, remain fixed. At inference both networks are frozen and process each image independently.

<!-- page -->

### 4.4   Measuring the signal and choosing a multiplier

For one image, let z = Wx be the first convolutional response before adding its bias. We subtract the mean within each of the four groups using the operator P from Section 2. We then compute one root mean square (RMS) across all N = 16 × 32 × 32 centered values. Our hand-written rule uses this statistic directly.

$$
s=\sqrt{\dfrac{1}{N}\sum_{i=1}^{N}(Pz)_i^2} \qquad \alpha(x)=\min\left(1,\dfrac{s}{0.12}\right)
$$

The denominator is a heuristic informed by the three preliminary classifiers in Experiment 8B. Their typical response magnitudes were about 0.20, 0.076 and 0.024 at the three exposures. For those values, the rule retains 100%, 63% and 20% of the bias, respectively. We fixed 0.12 before evaluating the rule on five new classifiers. The input statistic also depends on content and noise, so it cannot uniquely identify exposure.

### 4.5   Learning the controller

The lighting controllers received log₂(max(s, 0.000001)) and used eight tanh hidden units followed by sigmoid outputs. One output scaled all first-layer biases together. Three outputs supplied one multiplier per layer. With 112 outputs, each channel received its own multiplier. At every controlled channel c we added α_c b_c to the bias-free response. Uncontrolled biases retained their original values.

We fitted a separate controller for each frozen classifier. At each update we rendered 32 new training scenes with textures sampled independently of class, each at all three exposures. Each scene retained its label across the three exposures. We minimized mean classification cross-entropy with Adam for 300 updates at learning rate 0.01, giving 28,800 labeled presentations per fit. We used the final weights. The controller received neither exposure labels nor target multipliers.

A fitted constant tested the benefit of responding to individual images. A 204-unit layerwise controller matched the channel controller to within one parameter. To probe reliance on individual channels, we replaced their multipliers with the within-layer mean for the same image without refitting. Appendix A.3 describes the impairment studies.

### 4.6   Paired comparisons and uncertainty

We measured top-1 accuracy on matched images. For the three-exposure mean, we weighted daylight, 1/8 and 1/64 equally. We computed differences within classifier before averaging across training seeds. Repeated views and noise draws shared the same underlying objects.

We reused development views to choose follow-up questions. We then recorded an internal protocol and locked new checkpoints before scoring. There was no public preregistration. Section 9 and the multiplier counts in Section 6 were added after we examined both panels.

The primary comparison was the hand-written rule against the original classifier on held-out synthetic shapes. We required a gain of at least two percentage points at 1/64 and a daylight change of at least −1 point. For support, both lower bounds of the descriptive 95% intervals had to meet those thresholds. An upper bound below either threshold indicated a miss. Other outcomes were inconclusive. Appendix B describes the paired bootstrap. The CIFAR-10 check and other planned comparisons were secondary.

<!-- page -->

## 5   From a training effect to an inference test

### 5.1   What changed during training?

At 1/64 intensity, a deeper network without convolutional biases or residual connections recognized 97.34% of clean images. The original classifier recognized 15.55%. We tested which architectural changes narrowed this gap.

In a three-seed screen (8A), widening the original classifier raised accuracy to 20.91%. Removing only the 16 first-layer biases before training raised accuracy to 61.43%. We matched the initial values of all shared parameters and used identical training batches. Removing the remaining convolutional biases as well gave 61.25%.

Removing every convolutional bias still left a 36.09-point gap to the deeper model. Training could also change the filters themselves. We therefore tested the original classifier without retraining. This isolates an inference effect while leaving the architectural gap unresolved.

### 5.2   Changing the bias after training

We froze the three original classifiers and varied only the fraction of first-layer bias retained at inference (8B). After group centering, the mean ratio of image-response RMS to bias RMS fell from 3.38 in daylight to 0.40 at 1/64 intensity. At that exposure, setting the bias to zero raised accuracy from 15.55% to 35.44%.

![Frozen first-layer bias sweep, with accuracy against percentage retained](manuscript/sweep.png)

*Figure 6. Mean clean accuracy across three frozen classifiers. Each point represents a tested setting. The dotted line marks chance (12.5%).*

At 1/64 intensity, all three classifiers peaked at one quarter of the original bias. Across 3,840 predictions, this setting corrected 1,767 errors and introduced 106 new errors, bringing accuracy to 58.80%. The same setting reduced daylight accuracy from 98.10% to 95.10%. At 1/8 intensity, the highest mean accuracy occurred at half bias.

### 5.3   Choosing the fraction from the image

We fixed the rule in Section 4.4 and tested it on five newly trained classifiers using the same development views (8C). It retained 99.9%, 63.3% and 20.1% of the bias on average in daylight, at 1/8 and at 1/64 intensity. At 1/64, accuracy rose from 16.42% to 64.31%, with gains of 33.83 to 65.31 percentage points across seeds. Daylight accuracy was unchanged for every classifier.

Retaining a fixed quarter of the bias yielded 62.91% at 1/64, but daylight accuracy fell from 97.55% to 79.17%. Across these two exposures, adaptation helped most in daylight. Appendix A traces the controller experiments that followed.

<!-- page -->

## 6   Recovery on held-out images

### 6.1   Does the rule work on new objects?

Ten new classifiers saw the same training identity pool with different initializations and training streams. The panel contained 30 unseen identities per class and eight views per identity, giving 1,920 views per exposure. We retained the denominator of 0.12.

All ten improved at 1/64. The mean gain was **36.16 percentage points** (descriptive 95% interval 27.23 to 45.01), ranging from 11.15 to 60.57 across classifiers. The daylight change was zero (interval 0.00 to 0.00). Both lower bounds met the primary criteria. The rule was designed to leave sufficiently strong responses alone. A post hoc check found a multiplier of exactly one in 99.93% of the 19,200 daylight cases, and no daylight prediction changed.

*Table 3. Held-out accuracy (%) without additional training. The same image measurement determined both bias scaling and input gain. The CIFAR-10 reference is the unmodified photograph.*

| Panel and method | Reference | 1/8 | 1/64 | Mean |
|---|---:|---:|---:|---:|
| Shapes, original | 97.41 | 88.03 | 19.11 | 68.18 |
| Shapes, bias scaling | 97.41 | 93.92 | 55.28 | 82.20 |
| Shapes, input gain | 97.41 | 93.92 | 55.38 | 82.23 |
| Shapes, clipped gain | 97.41 | 93.92 | 55.43 | 82.25 |
| CIFAR-10, original | 65.54 | 42.03 | 15.07 | 40.88 |
| CIFAR-10, bias scaling | 65.27 | 63.19 | 58.41 | 62.29 |
| CIFAR-10, input gain | 65.27 | 63.18 | 58.42 | 62.29 |
| CIFAR-10, clipped gain | 65.29 | 63.16 | 58.49 | 62.31 |

### 6.2   Matched gain on encoded pixels

We used the same first-layer measurement to set either the bias multiplier or the reciprocal input gain (Section 2). We computed α once from each encoded image x and fed x/α to the unchanged classifier, either directly or clipped to [0, 1], without re-encoding. No α was zero. Both gain conditions retained the original ε, so the identity in Section 2 did not guarantee a match.

At 1/64 intensity, scaling the bias trailed unclipped gain by 0.10 points on shapes (paired difference interval −0.24 to +0.02). The prespecified two-point advantage over gain was absent. These close accuracies do not establish identical predictions or formal equivalence.

### 6.3   Does recovery extend to photographs?

We trained three ten-class CNNs on the 50,000 original CIFAR-10 training images [9]. For each of the 10,000 test photographs we inverted the sRGB transfer function, scaled linear intensity and re-encoded to eight bits. We preserved the original bytes for the reference condition.

At 1/64, the rule gained 41.61, 45.80 and 42.62 points. Reference changes were −0.35, −0.48 and 0.00 points. The mean gain of 43.34 and reference loss of 0.28 met the same criteria. A post hoc check found that the multiplier was one in 75.26% of reference cases. The rule changed 667 of 30,000 predictions.

<!-- page -->

## 7   What does channel control add?

The scalar rule recovered recognition without fitting new parameters. We next asked whether labeled examples could teach a more effective adjustment and how much of that benefit required a different setting for each image. These comparisons used the ten new classifiers and held-out synthetic identities. We did not fit controllers on CIFAR-10.

### 7.1   Comparisons with matched training data

For each classifier we supplied all six adaptation methods with the same 28,800 labeled presentations in the same order. The four learned controllers used the single response statistic in Section 4.5. A fifth method fitted 112 image-independent sigmoid multipliers from zero logits using the same optimizer and schedule. The sixth updated all weights of a separate classifier copy using AdamW for 300 steps at learning rate 0.0001 and weight decay 0.01.

*Table 4. Held-out synthetic accuracy (%). Only the final row updates classifier weights. The wider layer controller has 1,023 trainable parameters and the channel controller has 1,024.*

| Method | Daylight | 1/8 | 1/64 | Mean |
|---|---:|---:|---:|---:|
| Original | 97.41 | 88.03 | 19.11 | 68.18 |
| First-layer scalar | 97.33 | 95.48 | 59.12 | 83.98 |
| Per layer | 97.48 | 95.64 | 61.60 | 84.91 |
| Per layer, wider | 97.60 | 95.58 | 60.90 | 84.69 |
| 112 fitted constants | 96.33 | 97.59 | 81.82 | 91.92 |
| Per channel | 98.59 | 98.52 | 88.36 | 95.16 |
| Full fine-tuning | 99.42 | 99.32 | 94.27 | 97.67 |

### 7.2   Separating fixed recalibration from image dependence

At 1/64 intensity, fitting 112 constants raised accuracy from 19.11% to 81.82%. This required one fitted value per channel, equivalent in count to **0.46% of the classifier’s 24,328 parameters**. The image-dependent controller reached 88.36%, a further 6.54 points.

Across exposures, channel control gained 3.24 points over constants and 10.47 over the wider layer controller. Both gains met the two-point threshold and the one-point daylight tolerance. The dynamic and fixed fits differed in parameter count and initialization. The two nearly equal-sized controllers differed in hidden width and output initialization. These comparisons evaluate the fitting procedures as a whole.

*Table 5. Channel controller minus each comparator, in percentage points. Intervals describe the paired three-exposure mean difference. Differences use unrounded values.*

| Comparator | Mean change | Lower 95% | Upper 95% | Daylight change |
|---|---:|---:|---:|---:|
| 112 fitted constants | +3.24 | +2.55 | +4.03 | +2.26 |
| Per layer, wider | +10.47 | +7.15 | +14.05 | +0.99 |
| Full fine-tuning | −2.51 | −3.39 | −1.74 | −0.82 |

### 7.3   When the classifier can change

Full fine-tuning achieved the highest accuracy at every exposure. Its lead over channel control was largest at 1/64 intensity (5.90 points). This comparison holds labels and update counts fixed. It covers one fine-tuning recipe and does not match parameter counts or computational cost.

<!-- page -->

## 8   A check on transfer without alignment

### 8.1   Changing the receiving classifier

For each design we tested ten original pairings and 90 directed transfers without alignment or recalibration. The recipient supplied its own response statistic and biases. We averaged the nine other donors within each recipient, then averaged across recipients.

![Paired mean accuracy by recipient before and after transfer](manuscript/recipients.png)

*Figure 7. Each line follows one classifier from its own controller to the mean of nine transferred controllers. Scores weight the three exposures equally.*

### 8.2   The ranking reversed on new classifiers

Channel control led the scalar by 11.18 points on original pairings and trailed by 15.84 after transfer. Both margins exceeded the planned two points. Because swaps shared classifiers, we omitted each classifier in turn as donor and recipient. The margins remained 10.10–11.83 and 14.45–17.24 points, respectively.

*Table 6. Three-exposure accuracy (%) and change from the original pairing in points. The last column isolates 1/64.*

| Controller | Own mean | Transfer mean | Change | Transfer at 1/64 |
|---|---:|---:|---:|---:|
| First-layer scalar | 83.98 | 81.26 | −2.72 | 52.60 |
| Per layer | 84.91 | 80.88 | −4.03 | 51.83 |
| Per channel | 95.16 | 65.42 | −29.74 | 29.39 |

Only scalar and layerwise transfer gained at least two mean points over the original with at most one point of daylight loss. No design stayed within two points of its own mean.

### 8.3   Channel permutation and controller portability

Hidden units can differ in order across networks [12]. Let Π permute first-layer channels within a GroupNorm group. Reorder the filters, biases and normalization scales and shifts together, then undo the permutation on the next convolution’s input weights. The classifier’s predictions and the controller’s pooled response statistic remain unchanged.

Reordering both biases b and multipliers a preserves their pairings under elementwise multiplication.

$$
\Pi(a\odot b)=(\Pi a)\odot(\Pi b)
$$

Scalar multipliers satisfy Πa = a. Unequal multipliers can fail even on a permuted copy of the same classifier. The reversal is therefore a check on direct reuse. Without an alignment experiment we cannot tell how much of the loss comes from channel order.

<!-- page -->

## 9   Post hoc tests of exposure correction

### 9.1   Matching the training mean

After seeing the held-out results, we asked whether input gain would work better in the space in which we dimmed the images. This comparison reuses both test panels. We made no changes to the original checkpoints, scoring rules or validation results.

Let x be the recorded RGB values divided by 255. For the linear method, D decodes sRGB and E encodes it. For the encoded control both functions are the identity. We averaged all channels and pixels of each training image in the chosen space and used the average of those means as the target T. For each test image we computed

$$
u=D(x),\qquad g=\max\left(1,\frac{T}{\max(\mathrm{mean}(u),10^{-8})}\right),\qquad x'=E(\min(gu,1)).
$$

The gain can only brighten. Clipping can leave the output below the target. We used floating-point outputs without a second round of byte quantization. Neither method uses labels, the true exposure or a paired reference image at inference.

The targets came from 640 daylight training renders and all 50,000 original CIFAR-10 training images. The linear and encoded means were 0.10771 and 0.21497 for shapes and 0.26292 and 0.47336 for photographs. Both methods used the same training images within each panel.

*Table 7. Post hoc mean matching on the frozen classifiers. Accuracy (%) uses the same images and exposure weights as Tables 3 and 4. Each pair differs only in the space used for measurement and amplification.*

| Panel and method | Reference | 1/8 | 1/64 | Mean |
|---|---:|---:|---:|---:|
| Shapes, encoded mean | 97.53 | 96.61 | 77.13 | 90.42 |
| Shapes, linear mean | 97.57 | 97.46 | 93.17 | 96.07 |
| CIFAR-10, encoded mean | 64.42 | 62.10 | 56.17 | 60.90 |
| CIFAR-10, linear mean | 64.52 | 64.26 | 63.40 | 64.06 |

### 9.2   Does the processing space matter?

At 1/64, linear mean matching beat encoded mean matching by 16.05 points on shapes and 7.22 on photographs. Every classifier favored linear gain at that intensity. The paired synthetic interval was 10.95 to 21.67 points. This contrast tests the space used for the whole correction, including how gain is estimated.

Changing the gain estimate alone also mattered. With clipping in both cases, encoded mean matching scored 77.13% against 55.43% for response-based gain on shapes, yet scored 56.17% against 58.49% on photographs. The choice of statistic helped on one panel and hurt on the other.

<!-- page -->

### 9.3   How much did the controller add?

At 1/64, linear mean matching reached 93.17% on shapes, compared with 88.36% for the channel controller and 94.27% for full fine-tuning. The simple correction beat the controller on nine of ten classifiers. At both brighter exposures the controller led by about one point.

*Table 8. Linear mean matching minus the channel controller on the same synthetic images, in percentage points. Intervals use the paired bootstrap in Appendix B. Wins count classifiers with a positive difference.*

| Exposure | Change | Lower 95% | Upper 95% | Wins out of 10 |
|---|---:|---:|---:|---:|
| Reference | −1.02 | −1.54 | −0.55 | 0 |
| 1/8 | −1.06 | −1.56 | −0.59 | 1 |
| 1/64 | +4.81 | +2.30 | +7.12 | 9 |
| Mean | +0.91 | −0.02 | +1.77 | 8 |

The interval for the three-exposure mean includes zero. The clearest advantage of linear correction was at the lowest intensity. These comparisons cannot tell us which transformation the controller learned.

![Paired changes for ten classifiers at low intensity and across exposures](manuscript/paired_exposure.png)

*Figure 8. Each number identifies the same classifier in both panels, in seed order 8101–8110. Positive values favor linear mean matching. Negative values favor the channel controller. Classifier 2 favored the controller by 3.44 points at 1/64.*

### 9.4   What happened on photographs?

At 1/64 intensity, linear mean matching beat the bias rule by 4.61, 4.26 and 6.09 points on the three classifiers. Its mean accuracy of 63.40% was 2.15 points below the original classifier on unmodified photographs. The gain over the bias rule averaged 4.99 points at 1/64 and 1.77 points across exposures.

On unmodified photographs the correction reduced accuracy from 65.54% to 64.52%. Its 1.02-point loss fell just outside the original one-point tolerance. The bias rule lost 0.28 points. We use that tolerance for context because we chose the new comparison after examining both test sets. We did not train a channel controller for photographs.

Relative to the bias rule, the changes on unmodified photographs in seed order were −1.30, +0.04 and −0.97 points. The choice between methods depends in part on the cost of changing a correctly exposed image.

<!-- page -->

### 9.5   Did the controller need dim examples?

The original classifier often saw textures associated with a particular class. During adaptation, the texture was sampled independently of class. Could extra training on these scenes, even in daylight, explain the controller’s improvement?

We repeated the fitting procedures on the ten synthetic classifiers with the same 300 updates and 32 underlying scenes per update. We kept only the daylight rendering of each scene. This preserved the scene sequence and removed both dim views, reducing the batch size from 96 to 32 and the total presentations from 28,800 to 9,600. The comparison therefore changes exposure diversity and presentation count together.

*Table 9. Post hoc synthetic checks. Each entry is accuracy (%) at the indicated exposure. The rightmost pair repeats the evaluation after linear mean matching. “All” denotes the original three-exposure fit. The unadapted classifier is included for reference.*

| Adaptation | Fit | Day | 1/64 | Corrected day | Corrected 1/64 |
|---|---|---:|---:|---:|---:|
| None | — | 97.41 | 19.11 | 97.57 | 93.17 |
| Constants | All | 96.33 | 81.82 | 95.85 | 86.32 |
| Constants | Day | 98.59 | 28.80 | 98.62 | 92.72 |
| Channel | All | 98.59 | 88.36 | 98.51 | 93.18 |
| Channel | Day | 98.78 | 23.48 | 98.86 | 94.05 |
| Fine-tuning | Day | 99.46 | 17.61 | 99.50 | 95.89 |

The daylight-only channel fit reached 98.78% in daylight, slightly above the 98.59% achieved with all three exposures. At 1/64 it reached just 23.48%, compared with 88.36% for the three-exposure fit. Thus extra daylight training reproduced the small daylight improvement but left most dark errors in place. The test cannot isolate texture sampling from other effects of additional training.

### 9.6   Combining exposure correction with adaptation

After linear correction, the original classifier and its three-exposure channel controller scored 93.17% and 93.18% at 1/64. A daylight-only channel fit reached 94.05% on the corrected images. The corresponding daylight-only fine-tuned classifier reached 95.89%, although it scored only 17.61% on uncorrected dark inputs.

These combinations were exploratory. We did not test every pairing, including linear correction with the three-exposure fine-tuned model. The near tie for the original channel controller does not establish equivalence or show that it learned to perform exposure correction.

<!-- page -->

## 10   Discussion

### 10.1   What did the dim images still contain?

On the synthetic panel, an unchanged classifier recognized only one in five shapes at 1/64 intensity. It recognized more than nine in ten after a single global exposure correction. The recorded pixels therefore retained considerable evidence of class identity. These scores say little about the recoverability of color, texture or other individual attributes.

There is a reason this correction works especially well here. Suppose a scene with linear mean m is dimmed by a uniform factor d. Ignore quantization and clipping. When the gain is active and the mean is above the numerical floor, the estimated gain is T/(dm). Applying it to the dimmed scene cancels d. The corrected scene is scaled by T/m, so a naturally dark object can still be brightened too much. Multiplying encoded values generally does not cancel the same factor across the sRGB transfer curve.

### 10.2   What did the bias experiment establish?

The frozen sweep shows that changing the relative strength of a learned offset can rescue predictions. The close numerical agreement with reciprocal gain explains why this result alone provides little reason to prefer an internal adjustment. The derivation concerns the first normalization layer. It does not explain the full architectural difference in Section 5.

Fitting 112 constants recovered substantial accuracy using 28,800 labeled presentations. A small number of adjustable values need not imply a small data requirement. The channel controller improved on those constants under matched training. Its advantage over a scalar disappeared when we swapped controllers between classifiers. Direct swaps test reuse without alignment. They leave the potential benefit of alignment open.

### 10.3   Scope and limitations

All validation models used one small CNN. The three CIFAR-10 models averaged 65.54% on the original photographs. The post hoc tests reuse images that motivated the comparisons. Their intervals describe variation within this study and cannot account for selecting the methods after inspection.

A single gain cannot independently adjust bright headlights and a pedestrian in shadow. Our simulation also omits changes in camera processing, motion and sensor noise. The exploratory noise test in Appendix A.3 changed the ordering of controllers. A dataset with separate real daytime and nighttime photographs, such as CODaN [16], would test a different question. These experiments establish no night-driving capability.

### 10.4   Conclusion

Bias scaling exposed a sensitivity of frozen classifiers to the strength of their inputs. At 1/64 intensity, linear-light mean matching alone outperformed the bias rule on both panels and the uncorrected channel controller on shapes. Some combinations of correction and adaptation went further. The tradeoffs at brighter exposures and the post hoc design limit that conclusion to the conditions studied.

<!-- page -->

## Appendix A.1   Development of the controllers

### Can classification errors teach the controller when to reduce the bias?

In development, all five scalar controllers learned to retain less of the first-layer bias as illumination fell, even though training supplied neither exposure labels nor target multipliers (8D). On average they retained 78.5% in daylight, 43.4% at 1/8 intensity and 13.7% at 1/64. The learned rule improved mean accuracy over the hand-written rule by 2.88 percentage points, with a 0.38-point gain over the original classifier in daylight. This met the exploratory two-point mean gain and one-point daylight loss criteria.

Could a single fixed setting per classifier do as well? We fitted one constant multiplier on the same labeled images. The largest gap appeared in daylight, where the image-dependent multiplier preserved 97.92% accuracy and the constant achieved 80.69%.

*Table A1. Clean recognition accuracy (%) on the same five frozen classifiers. The mean gives each exposure equal weight. Counts exclude the frozen classifier.*

| Controller | Parameters | Daylight | 1/8 | 1/64 | Mean |
|---|---:|---:|---:|---:|---:|
| Unmodified | 0 | 97.55 | 83.88 | 16.42 | 65.95 |
| Fixed quarter | 0 | 79.17 | 95.70 | 62.91 | 79.26 |
| Fitted constant | 1 | 80.69 | 94.70 | 65.75 | 80.38 |
| Hand-written rule | 0 | 97.55 | 94.58 | 64.31 | 85.48 |
| First-layer scalar | 25 | 97.92 | 97.39 | 69.77 | 88.36 |
| Per layer | 43 | 98.48 | 97.89 | 71.95 | 89.44 |
| Per layer, wider | 1,023 | 98.53 | 97.63 | 71.58 | 89.24 |
| Per channel | 1,024 | 99.03 | 98.97 | 91.73 | 96.58 |

### One multiplier per layer or one per channel?

We held the controller input fixed at one number per image, the log RMS from Section 4.5. Giving each convolutional layer its own multiplier improved mean accuracy by 1.08 points over first-layer control (8E), below the two-point threshold. Giving each of the 112 channels its own multiplier improved the mean by a further 7.14 points (8F). All five classifiers improved, by 4.71 to 10.52 points. Daylight accuracy rose by 0.55 points.

To test whether parameter count could explain the gain, we widened the three-output controller from 8 to 204 hidden units. The two controllers now had nearly equal parameter counts. Their largest gap appeared at 1/64 intensity, where the wider layer controller reached 71.58% and the channel controller reached 91.73%. This comparison favors separate channel outputs, although hidden width and initialization also differed.

### Which layers needed separate channel settings?

For each image, we replaced the 16 first-layer multipliers with their mean, leaving the deeper settings intact. At 1/64 intensity, accuracy fell from 91.73% to 67.59%. Averaging only the deeper multipliers within each layer left accuracy at 89.64%. Averaging within all three layers gave 62.53%. The fitted controllers relied most on first-layer differences. Averaging can also change the magnitude of the bias vector, so these tests cannot isolate individual filters.

The fitted constant in Table A1 controls one scalar. This left open how much of the gain 112 fixed multipliers could achieve. We added that comparison to the held-out lighting study (Section 7).

<!-- page -->

## Appendix A.2   Exploratory controller transfers

### Swapping controllers between frozen classifiers

In Experiment 8H, we tested each controller unchanged on five independently trained classifiers of the same architecture. Each recipient supplied its own response strength and biases. We kept channel indices fixed and performed no recalibration. We averaged the four other donors’ scores within each recipient, then averaged across recipients. The 20 transfers per controller type share classifiers and are statistically dependent.

![Transfer matrices for first-layer and channel control at one sixty-fourth intensity](manuscript/swaps.png)

*Figure A1. Accuracy (%) at 1/64 intensity. Each row holds the classifier fixed while the controller changes across columns. Outlines mark original pairings. Indices 1–5 correspond to seeds 7001–7005.*

The best channel transfer occurred when classifier 5 used classifier 1’s controller. Accuracy fell from 93.91% to 72.89% on the same images. Even this transfer scored below the weakest original channel pairing (89.84%).

### Which controllers remained useful?

*Table A2. Clean accuracy (%) across the three exposures. Change is the transferred mean minus the original pairing’s mean, in percentage points. The last column isolates the dimmest exposure.*

| Output scope | Own mean | Transfer mean | Change | Transfer at 1/64 |
|---|---:|---:|---:|---:|
| First layer | 88.36 | 84.91 | −3.45 | 60.25 |
| Each layer | 89.44 | 84.79 | −4.65 | 60.97 |
| Each channel | 96.58 | 71.26 | −25.32 | 40.00 |

We defined useful transfer as a gain of at least two points in mean accuracy over the unmodified classifier (65.95%) with at most one point of daylight loss. First-layer and layerwise control met both criteria. Their means were within one point of the hand-written rule (85.48%). Channel control gained 5.31 points on average but cost 7.46 points in daylight. No controller type stayed within two points of its own original mean.

A shared multiplier treats all channels alike. A separate multiplier for each index may act on different features across classifiers. These swaps cannot distinguish channel mismatch from differences in learned biases or response distributions.

<!-- page -->

## Appendix A.3   Limits across imaging conditions

### Does the channel advantage survive sensor noise?

At 1/64 intensity, the dimmest exposure used in training, channel control still led layerwise control under simulated sensor noise (87.68% versus 68.20%). Two stops darker, at 1/256 intensity, the two methods were nearly tied on clean images (59.78% versus 59.89%). With noise, channel control fell to 28.55% while layerwise control reached 39.71%. On clean, entirely black inputs at 1/65,536 intensity, all methods scored at chance (12.50%).

For each color channel we drew independent Poisson counts with mean 4,096 times the exposed linear intensity, added Gaussian read noise with standard deviation two counts, divided by 4,096 and clipped to [0, 1] before encoding. We averaged accuracy over three shared draws per view. We did not calibrate the simulation to a camera.

### Does a lighting controller help with other impairments?

We applied four daylight impairments separately at three strengths each (8G). For the noise condition alone, we added Gaussian noise directly to encoded RGB values. The lighting controller improved mean accuracy by only 0.66 percentage points over the unmodified classifier, below our two-point threshold.

*Table A3. Daylight accuracy (%) averaged over three strengths per impairment. The last two columns use identical training batches of clean and impaired daylight images. The impairment mean excludes clean views.*

| Condition | Original | Lighting controller | 112 constants | Impairment controller |
|---|---:|---:|---:|---:|
| Fog | 14.01 | 14.28 | 16.04 | 18.59 |
| Motion blur | 36.82 | 38.80 | 49.24 | 52.24 |
| Noise | 51.63 | 49.02 | 60.63 | 68.34 |
| Partial occlusion | 69.31 | 72.29 | 76.69 | 78.54 |
| Impairment mean | 42.94 | 43.60 | 50.65 | 54.43 |
| Clean daylight | 97.55 | 99.03 | 95.28 | 95.20 |

For each classifier, we fitted 112 constants and an image-dependent controller on the same 28,800 labeled presentations. Fixed multipliers gained 7.71 points over the original. The impairment controller gained a further 3.78 points, but clean daylight accuracy fell 2.34 points below the original, exceeding our one-point limit. At 1/64 intensity the impairment controller scored 17.81%. We trained it from scratch, so this score measures generalization to dim light.

### Can one controller handle all 15 conditions?

We trained three new channel controllers on the 12 impairments and three clean exposures, weighting each condition equally (8G.2). Mean accuracy reached 59.08% using response strength alone. Adding contrast, edge density and spatial variation gave the highest mean (62.55%). Adding learned image features instead gave 61.63% overall and the best joint result at 1/64 intensity (85.75%).

Both richer inputs gained over two points relative to response strength alone, but all three controllers lost more than one point in clean daylight. When we transferred them between classifiers as in Appendix A.2, their means fell to 40.33–40.61%, below the unmodified classifiers’ 47.54%.

<!-- page -->

## Appendix B   Reproduction and uncertainty

Experiments 8A–8B used seeds 6901–6903 and 8C–8H used seeds 7001–7005. The renderer used world seed 74 and development panel seed 451. Each identity had equal weight.

| Record | Comparison | Evidence used here |
|---|---|---|
| 8A–8B | Architecture and frozen sweep | Section 5 and Figure 6 |
| 8C–8D | Hand rule and first-layer controller | Section 5 and Table A1 |
| 8E–8F | Layer and channel granularity | Appendices A.1 and A.3 |
| 8G–8G.2 | Impairments and joint training | Appendix A.3 and Table A3 |
| 8H | Directed transfers | Figure A1 and Table A2 |

Training streams were matched within each task. Per-channel output rows initially copied the corresponding untrained layer output. Each row could then change independently. The wider three-output control used ordinary linear initialization. The joint controllers used 1,024, 1,048 or 1,496 parameters. The learned encoder used two stride-two convolutions with four then eight channels, ReLUs and global average pooling.

For fog we mixed linear RGB with airlight 0.75 at fractions 0.15, 0.35 and 0.60. Motion blur averaged 5, 9 or 15 neighboring pixels on one axis. Encoded RGB noise had standard deviations of 15, 35 or 60 on a 255-point scale. Gray occluders were squares of side 8, 12 or 16 pixels. Each view shared orientation, noise field or square center across strengths. The joint mean weights each of five families equally. Four of those families are daylight impairments.

### Development intervals

For each clean three-light contrast, we enumerated all 3,125 ordered resamples of five paired seed differences with replacement. The 2.5th and 97.5th empirical percentiles give descriptive 95% bootstrap intervals in percentage points. These post hoc intervals condition on the fixed panel and observed seeds. They exclude uncertainty from choosing the experiments or sampling new identities.

| Comparison | Mean gain | Lower | Upper |
|---|---:|---:|---:|
| Scalar minus hand-written rule | 2.88 | 0.34 | 5.42 |
| Layer minus scalar | 1.08 | 0.34 | 2.15 |
| Channel minus layer | 7.14 | 5.35 | 8.92 |
| Channel minus wider layer | 7.33 | 5.43 | 9.24 |

### CIFAR-10 training

For CIFAR-10 [9] we replaced the eight outputs with ten. Each classifier (seeds 8201–8203) trained from scratch for 20 epochs with shuffled batches of 128 including the last partial batch. We used cross-entropy and AdamW at 0.001 with weight decay 0.01. We divided RGB bytes by 255 without augmentation or further standardization and retained the final weights. We report individual changes for these three seeds without population intervals.

<!-- page -->

## Held-out evaluation and research record

We used synthetic training seeds 8101–8110 and panel seed 8451. The classifier seeds determined initialization and training streams. We computed top-1 accuracy by averaging views within identity, identities within class and classes within each seed. The balanced design gives every view equal weight.

We generated 10,000 paired bootstrap replicates with random seed 8452. Each draw independently sampled ten classifier seeds and 30 identities per class, with replacement. We crossed the sampled classifiers with the same sampled identities, retaining all eight views, exposures and methods together. We report the 2.5th and 97.5th percentiles. These descriptive intervals reflect variation in classifiers and test identities within the synthetic generator. They do not account for architecture selection or generalization to other datasets.

### Data and code availability

The [research repository](https://github.com/dicroce/bias-scaling) contains the original study snapshot. The internal plan and implementation identifiers c90a08b and ea557cd refer to the working repository. The public snapshot does not preserve that history or independently establish when the plan was written. CIFAR-10 is available from its authors [9].

### Verification

We locked 13 classifier checkpoints and their adaptations before the original scoring pass. We checked the counts, paired differences and transfers from archived predictions. Subsequent replays and post hoc tests reused the panels. For Section 9 we verified the original input digests and predictions, used the first 20 daylight batches of training stream 18101 for the synthetic target and repeated the paired bootstrap with the same seed.

### Use of AI tools

The author used OpenAI Codex for experimental design, implementation, analysis, literature review and drafting. A separate AI review by Opus 5.6 proposed linear-light normalization and the daylight-only control and supplied comparison scripts. We reran those checks and extended the normalization comparison to photographs.

<!-- page -->

## References

[1] Wu, Y. and He, K. (2018). [Group Normalization](https://arxiv.org/pdf/1803.08494). ECCV, Section 3.

[2] Kang, D., Dhar, D. and Chan, A. B. (2017). [Incorporating Side Information by Adaptive Convolution](https://proceedings.neurips.cc/paper_files/paper/2017/file/e7e23670481ac78b3c4122a99ba60573-Paper.pdf). NeurIPS, CNN-X baseline and footnote 3.

[3] Chen, Y. et al. (2020). [Dynamic Convolution: Attention over Convolution Kernels](https://arxiv.org/pdf/1912.03458). CVPR, Section 3.1.

[4] Perez, E. et al. (2018). [FiLM: Visual Reasoning with a General Conditioning Layer](https://arxiv.org/pdf/1709.07871). AAAI, Section 2.1.

[5] Jin, Z.-R. et al. (2021). [LAConv: Local Adaptive Convolution for Image Fusion](https://arxiv.org/pdf/2107.11617). arXiv:2107.11617, Section 3.2.

[6] Mohan, S. et al. (2020). [Robust and Interpretable Blind Image Denoising via Bias-Free Convolutional Neural Networks](https://arxiv.org/pdf/1906.05478). ICLR, Section 4.

[7] de Vries, H. et al. (2017). [Modulating Early Visual Processing by Language](https://arxiv.org/pdf/1707.00683). NeurIPS, pp. 3–4.

[8] Fan, Y. et al. (2024). [Low-FaceNet: Face Recognition-Driven Low-Light Image Enhancement](https://dongl-group.github.io/pdf/Low-FaceNet_Face_Recognition-Driven_Low-Light_Image_Enhancement.pdf). IEEE Transactions on Instrumentation and Measurement, 73, 5019413.

[9] Krizhevsky, A. (2009). [Learning Multiple Layers of Features from Tiny Images](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf). Technical report, University of Toronto, Chapter 3. [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html).

[10] Hu, J., Shen, L. and Sun, G. (2018). [Squeeze-and-Excitation Networks](https://openaccess.thecvf.com/content_cvpr_2018/papers/Hu_Squeeze-and-Excitation_Networks_CVPR_2018_paper.pdf). CVPR.

[11] Ben Zaken, E., Goldberg, Y. and Ravfogel, S. (2022). [BitFit: Simple Parameter-efficient Fine-tuning for Transformer-based Masked Language-models](https://aclanthology.org/2022.acl-short.1/). ACL.

[12] Ainsworth, S. K., Hayase, J. and Srinivasa, S. (2023). [Git Re-Basin: Merging Models modulo Permutation Symmetries](https://arxiv.org/abs/2209.04836). ICLR.

[13] Wang, D. et al. (2021). [Tent: Fully Test-Time Adaptation by Entropy Minimization](https://arxiv.org/abs/2006.10726). ICLR.

[14] Rad, M., Roth, P. M. and Lepetit, V. (2020). [ALCN: Adaptive Local Contrast Normalization](https://arxiv.org/abs/2004.07945). arXiv:2004.07945.

[15] Saied, Y. and Fleuret, F. (2026). [Normalization Equivariance for Arbitrary Backbones, with Application to Image Denoising](https://arxiv.org/abs/2605.08193). arXiv:2605.08193.

[16] [Common Objects Day and Night (CODaN)](https://github.com/Attila94/CODaN). Dataset and evaluation splits.
