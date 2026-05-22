function predict() {

    let input = document.getElementById("file");

    let file = input.files[0];  

    if (!file) {
        alert("Please select an image");
        return;
    }

    let formData = new FormData();
    formData.append("image", file);

    fetch("/predict", {
    method: "POST",
    body: formData
})
.then(res => res.json())
.then(data => {

    let html = "";

    html += "<b>Main Prediction</b><br>";
    html += "Crop : " + data.crop + "<br>";
    html += "Disease : " + data.disease + "<br>";
    html += "Confidence : " + data.confidence + "%<br>";
    let badgeClass = data.reliability.toLowerCase();

    html += "Reliability : <span class='badge "+badgeClass+"'>" 
        + data.reliability + "</span><br>";

    html += "Health status : " + data.health_status + "<br>";
    html += "Confidence margin : " + data.confidence_margin + "%<br>";
    html += "Uncertainty (entropy) : " + data.uncertainty + "<br>";
    html += "Image quality : " + data.image_quality + "<br>";
    html += "Advisory : " + data.advice + "<br><br>";


    html += "<b>Top-3 Predictions</b><br>";

    data.top3.forEach((item, index) => {
        html += (index + 1) + ". " + item.class +
                " : " + item.confidence + "%<br>";
    });

    html += "<br><b>Model Information</b><br>";
    html += "Model : " + data.model_info.model + "<br>";
    html += "Input size : " + data.model_info.input_size + "<br>";
    html += "Dataset : " + data.model_info.dataset + "<br>";

    document.getElementById("result").innerHTML = html;

})

    .catch(error => {
        console.error(error);
        alert("Error connecting to backend");
    });
}
