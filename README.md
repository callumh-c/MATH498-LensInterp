# Lens Interpretation

Please use the virtual environment attached to run this python file. It will output two PNG files in a `figures` folder, one for logit lens and one for tuned lens.

## Discussion

![Logit Lens](figures/logit_lens.png)
![Tuned Lens](figures/tuned_lens.png)

The above visualizations are produced by the attached python file. They demonstrate the ratio between the correct result and the top predicted token. As can be seen, the logit lens tends to produce very poor results. On the other hand, the tuned lens seems to produce much better results, with much higher proportions in general. Additionally, the tuned lens seems to have much earlier accurate results than the logit lens. This is what we expect.

These do a good job of demonstrating the change in output as the model approaches its final output. Generally, it also improves with each block. However, this still does not do a great job of telling us what the model is actually doing. It shows the change in output as each block is passed through, but still doesn't tell us much at all about how the model is actually working.
