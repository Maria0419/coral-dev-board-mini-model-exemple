import numpy as np

from model import iter_conv_layers, normalize_model_config


def build_keras_model(model_config, image_height, image_width, batch_size=None):
    import tensorflow as tf

    cfg = normalize_model_config(model_config)


    params = cfg["params"]
    channels = params.get("channels", 32)
    layers = params.get("layers", 13)
    kernel_size = params.get("kernel_size", 3)

    inputs = tf.keras.Input(
        batch_size=batch_size,
        shape=(image_height, image_width, 1),
        name="input",
    )
    x = inputs
    for index in range(layers - 1):
        x = tf.keras.layers.Conv2D(
            filters=channels,
            kernel_size=kernel_size,
            padding="same",
            use_bias=True,
            activation=None,
            name=f"conv_{index:02d}",
        )(x)
        x = tf.keras.layers.ReLU(name=f"relu_{index:02d}")(x)
    outputs = tf.keras.layers.Conv2D(
        filters=1,
        kernel_size=1,
        padding="valid",
        use_bias=True,
        activation=None,
        name="logits",
    )(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="square_seg")


def copy_conv_weights_from_torch(torch_model, keras_model):
    torch_layers = list(iter_conv_layers(torch_model))
    keras_layers = [layer for layer in keras_model.layers if layer.__class__.__name__ == "Conv2D"]


    for torch_layer, keras_layer in zip(torch_layers, keras_layers):
        weight = torch_layer.weight.detach().cpu().numpy()
        weight = np.transpose(weight, (2, 3, 1, 0))
        bias = torch_layer.bias.detach().cpu().numpy() if torch_layer.bias is not None else None
        keras_layer.set_weights([weight, bias] if bias is not None else [weight])


def run_keras_logits(keras_model, nchw_input):
    nhwc_input = np.transpose(nchw_input, (0, 2, 3, 1))
    nhwc_output = keras_model(nhwc_input, training=False).numpy()
    return np.transpose(nhwc_output, (0, 3, 1, 2))
