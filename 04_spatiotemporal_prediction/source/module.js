

var pincode = 500055;
    url='https://api.postalpincode.in/pincode/'+ pincode;
    fetch(url) 
      .then(response => response.text())  
    .then(html => {             
var tpara = html.split(',');

console.log(tpara);
    })
      .catch(err => console.log('Request Failed', err));