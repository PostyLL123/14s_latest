forward: decoder_input = x[-1]+y[:-1]
inference: first_input = x[-1]
修复了之前valid 的bug 之前用的都是forward 使用ddp包裹model后，除了forward之外的模块都得使用model.module