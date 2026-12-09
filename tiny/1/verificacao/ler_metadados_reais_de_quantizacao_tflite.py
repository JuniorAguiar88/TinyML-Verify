import tensorflow as tf
it = tf.lite.Interpreter(model_path="modelo_cardiaco_int8.tflite")
it.allocate_tensors()
for d in it.get_input_details() + it.get_output_details():
    print(d['name'], d['dtype'], d['shape'], d['quantization'])