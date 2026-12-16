import tensorflow as tf 
from .config import IMAGE_SIZE, BATCH_SIZE, SEED, CLASS_NAMES, CHANNEL, LEARNING_RATE



def build_model():
    tf.keras.utils.set_random_seed(SEED)

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(*IMAGE_SIZE, CHANNEL)),
        tf.keras.layers.Rescaling(1.0 / 255),
        tf.keras.layers.Conv2D(16, (3, 3), padding="same", activation="relu", name="conv1"),
        tf.keras.layers.MaxPooling2D((2, 2), name="pool1"),

        tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv2"),
        tf.keras.layers.MaxPooling2D((2, 2), name="pool2"),

        tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv3"),
        tf.keras.layers.MaxPooling2D((2, 2), name="pool3"),

        tf.keras.layers.GlobalAveragePooling2D(name="global_pooling"),
        tf.keras.layers.Dense(32, activation="relu", name="hidden"),
        tf.keras.layers.Dropout(0.3, name="dropout"),
        tf.keras.layers.Dense(1, activation="sigmoid", name="output"),
    ], name="xray_cnn")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model

# def build_model():
#     tf.keras.utils.set_random_seed(SEED)

#     model = tf.keras.Sequential([
#         tf.keras.Input(
#             (*IMAGE_SIZE, CHANNEL),
#             tf.keras.layers.Rescaling(1.0/255), 
#             tf.keras.layers.Conv2D(filters=16, kernel_size=(3, 3), padding="same", activation="relu", name="conv1"),
#             tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="pool1"),

#             # 2nd conv layer
#             tf.keras.layers.Conv2D(filters=32, kernel_size=(3, 3), padding="same", activation="relu", name="conv2"),
#             tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="pool2"),

#             # 3rd conv layer
#             tf.keras.layers.Conv2D(filters=64, kernel_size=(3, 3), padding="same", activation="relu", name="conv3"),
#             tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="pool3"),

#             # feature aggregation
#             tf.keras.layers.GlobalAveragePooling2D(name="global_pooling"),

#             # hidden layer
#             tf.keras.layers.Dense(units=32, activation="relu", name="hidden"),

#             # reduce the overfitting
#             tf.keras.layers.Dropout(rate=0.3, name='dropout'),
#             # output layer
#             tf.keras.layers.Dense(units=1, activation="sigmoid", name="output")

#             )
#     ], name="xray_cnn")


#     model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE), loss="binary_crossentropy", metric=["accuracy"])
#     return model


if __name__ == "__main__":
    model = build_model()

    model.summary()

    print(model.input_shape)
    print(model.output_shape)
    print(model.count_params())