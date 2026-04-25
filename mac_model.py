import tensorflow as tf
from tensorflow.keras.layers import Dense, LSTM, Conv2D, Reshape, Dropout, Concatenate
from tensorflow.keras.initializers import Zeros
from tensorflow.keras.activations import softmax


# -------------------- CONTROL UNIT --------------------
class ControlUnit(tf.keras.layers.Layer):
    def __init__(self, dim, max_step=12):
        super().__init__()
        self.position_aware = [Dense(dim) for _ in range(max_step)]
        self.control_question = Dense(dim)
        self.attn = Dense(1)
        self.concat = Concatenate()
        self.max_step = max_step

    def call(self, step, context, question, control):
        position_aware = tf.switch_case(
            step,
            branch_fns=[lambda: self.position_aware[i](question) for i in range(self.max_step)]
        )

        control_question = self.concat([control, position_aware])
        control_question = self.control_question(control_question)
        control_question = tf.expand_dims(control_question, -1)

        context_tr = tf.transpose(context, [0, 2, 1])
        attn = self.attn(control_question * context_tr)
        attn = softmax(attn, 1)

        next_control = tf.reduce_sum(attn * context_tr, -1)
        return next_control


# -------------------- FiLM --------------------
class FiLMGenerator(tf.keras.layers.Layer):
    def __init__(self, dim):
        super().__init__()
        self.gamma = Dense(dim)
        self.beta = Dense(dim)

    def call(self, control):
        return self.gamma(control), self.beta(control)


def apply_film(features, gamma, beta):
    gamma = tf.expand_dims(gamma, 1)
    beta = tf.expand_dims(beta, 1)
    return gamma * features + beta


# -------------------- CROSS ATTENTION --------------------
class CrossAttentionReadUnit(tf.keras.layers.Layer):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.mha = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=dim
        )
        self.proj = Dense(dim)

    def call(self, knowledge, control):
        query = tf.expand_dims(control, 1)
        attended = self.mha(query=query, key=knowledge, value=knowledge)
        return tf.squeeze(self.proj(attended), axis=1)


# -------------------- MAC UNIT --------------------
class MACUnit(tf.keras.layers.Layer):
    def __init__(self, dim, max_step=3, dropout_rate=0.15):
        super().__init__()

        self.control = ControlUnit(dim, max_step)
        self.film = FiLMGenerator(dim)
        self.cross_attn = CrossAttentionReadUnit(dim)

        self.write = Dense(dim)
        self.norm = tf.keras.layers.LayerNormalization()
        self.dropout = Dropout(dropout_rate)

        self.mem_0 = self.add_weight(shape=(1, dim), initializer=Zeros())
        self.control_0 = self.add_weight(shape=(1, dim), initializer=Zeros())

        self.max_step = max_step
        self.dim = dim

    def call(self, context, question, knowledge):
        b_size = tf.shape(question)[0]

        control = tf.tile(self.control_0, [b_size, 1])
        memory = tf.tile(self.mem_0, [b_size, 1])

        for i in range(self.max_step):
            control = self.control(i, context, question, control)

            gamma, beta = self.film(control)
            mod_knowledge = apply_film(knowledge, gamma, beta)

            read = self.cross_attn(mod_knowledge, control)
            read = self.dropout(read)

            new_memory = self.write(tf.concat([memory, read], axis=-1))
            memory = self.norm(memory + new_memory)

        return memory


# =========================================================
# ✅ SAME NAME: MACNetwork (pipeline-safe)
# =========================================================
class MACNetwork(tf.keras.layers.Layer):
    def __init__(self, n_vocab=100, dim=128, embed_hidden=300,
                 max_step=4, n_classes=28, dropout=0.15):
        super().__init__()

        self.dim = dim
        self.dropout = Dropout(dropout)

        # ---------------- IMAGE ENCODER ----------------
        self.conv = Conv2D(dim, 3, padding='same', activation='elu')
        self.conv1 = Conv2D(dim, 3, padding='same', activation='elu')

        # ---------------- TEXT ENCODER ----------------
        self.lstm = LSTM(embed_hidden, return_sequences=True, return_state=True)
        self.lstm_proj = Dense(dim)

        # =====================================================
        # 🔥 HIERARCHY (but naming preserved)
        # =====================================================
        self.image_mac = MACUnit(dim, max_step=2, dropout_rate=dropout)
        self.text_mac = MACUnit(dim, max_step=2, dropout_rate=dropout)

        # KEEP NAME SAME → this replaces original MAC
        self.mac = MACUnit(dim, max_step=4, dropout_rate=dropout)

        # ---------------- CLASSIFIER ----------------
        self.classifier = Dense(dim, activation='elu')
        self.out = Dense(n_classes)

    def call(self, x):
        image, question = x

        # ---------------- IMAGE ----------------
        img = self.conv1(self.conv(image))
        img = Reshape([-1, self.dim])(img)
        img = self.dropout(img)

        # ---------------- TEXT ----------------
        lstm_out, h, _ = self.lstm(question)
        lstm_out = self.lstm_proj(lstm_out)
        lstm_out = self.dropout(lstm_out)

        # =====================================================
        # 🔹 LEVEL 1: INTRA-MODAL
        # =====================================================
        dummy_context = tf.zeros_like(lstm_out)

        img_mem = self.image_mac(dummy_context, h, img)
        txt_mem = self.text_mac(lstm_out, h, lstm_out)

        # =====================================================
        # 🔹 LEVEL 2: CROSS-MODAL (uses original name "mac")
        # =====================================================
        memory = self.mac(lstm_out, txt_mem, img)

        # =====================================================
        # 🔹 LEVEL 3: TASK
        # =====================================================
        out = memory + txt_mem + img_mem  # additive fusion
        out = self.dropout(out)

        out = self.classifier(out)
        out = self.out(out)

        return out